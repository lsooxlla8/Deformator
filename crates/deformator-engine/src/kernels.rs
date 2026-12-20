//! Custom fused CubeCL GPU kernels for DeFormer (toggleable at runtime via Settings).
//!
//! 1. `rms_norm_rope_4d_checked`: Fuses fp32 `RMSNorm` + scale + 2-axis `FIS-RoPE` on
//!    `Q`/`K [B, H, L, D]` into a single GPU kernel dispatch with zero intermediate VRAM
//!    writes (replacing ~12 Burn tensor ops + flip/mul/add).
//! 2. `group_norm1_3d_checked`: Fuses fp32 `GroupNorm(1, C)` + affine `weight * x + bias` +
//!    optional `SiLU` on `[N, C, T]` into a single shared-memory reduction GPU kernel
//!    (replacing ~10–11 Burn tensor ops in `GatedConvLayer`).
//!
//! When disabled (`set_fused_kernels_enabled(false)`) or running on a non-CubeCL backend
//! (e.g. CPU Flex), all functions transparently fall back to standard Burn tensor ops.

use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::{DType, Tensor};
use burn_backend::cubecl::dtype_to_storage_type;
use burn_cubecl::kernel::into_contiguous;
use burn_cubecl::ops::numeric::empty_device_dtype;
use burn_cubecl::tensor::CubeTensor;
use burn_cubecl::{Cube, CubeBackend};
use burn_fusion::stream::{Operation, StreamId};
use burn_fusion::{ExecutionError, FusionBackend, FusionRuntime};
use burn_ir::{CustomOpIr, HandleContainer, OperationIr, TensorIr};
use cubecl::calculate_cube_count_elemwise;
use cubecl::prelude::*;
use cubecl::std::tensor::layout::linear::{LinearView, LinearViewMut};

type CubeFusionRt = <CubeBackend as FusionBackend>::FusionRuntime;
type CubeFusionHandle = <CubeFusionRt as FusionRuntime>::FusionHandle;

static FUSED_KERNELS_ENABLED: AtomicBool = AtomicBool::new(true);

/// Enable or disable custom fused CubeCL kernels at runtime (default: enabled).
pub fn set_fused_kernels_enabled(enabled: bool) {
    FUSED_KERNELS_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Returns whether custom fused CubeCL kernels are currently enabled.
pub fn fused_kernels_enabled() -> bool {
    FUSED_KERNELS_ENABLED.load(Ordering::Relaxed)
}

// ============================================================================
// Kernel 1: Fused RMSNorm (fp32) + Scale + 2-Axis FIS-RoPE on [B, H, L, D]
// ============================================================================

#[cube(launch_unchecked, address_type = "dynamic")]
fn rms_norm_rope_kernel<E: Float>(
    x: LinearView<'_, E>,
    scale: LinearView<'_, E>,
    cos: LinearView<'_, E>,
    sin_signed: LinearView<'_, E>,
    mut out: LinearViewMut<'_, E>,
    total_rows: usize,
    seq_len: usize,
    head_dim: usize,
    eps: f32,
    #[define(E)] _dtype: ElemType,
) {
    let row = ABSOLUTE_POS;
    if row >= total_rows {
        terminate!();
    }

    let l = row % seq_len;
    let row_base = row * head_dim;
    let rope_base = l * head_dim;

    // Pass 1: RMS in fp32 (matches PyTorch DeFormer RMSNorm precision)
    let mut sum_sq = 0.0f32;
    for d in 0..head_dim {
        let v = f32::cast_from(x.read(row_base + d));
        sum_sq += v * v;
    }
    let inv_rms = 1.0f32 / f32::sqrt(sum_sq / f32::cast_from(head_dim) + eps);

    // Pass 2: normalize, scale, and apply interleaved-pair FIS-RoPE in one pass
    let half_d = head_dim / 2;
    for p in 0..half_d {
        let d0 = p * 2;
        let d1 = d0 + 1;

        let y0 = f32::cast_from(x.read(row_base + d0)) * inv_rms * f32::cast_from(scale.read(d0));
        let y1 = f32::cast_from(x.read(row_base + d1)) * inv_rms * f32::cast_from(scale.read(d1));

        let c0 = f32::cast_from(cos.read(rope_base + d0));
        let s0 = f32::cast_from(sin_signed.read(rope_base + d0));
        let c1 = f32::cast_from(cos.read(rope_base + d1));
        let s1 = f32::cast_from(sin_signed.read(rope_base + d1));

        out.write(row_base + d0, E::cast_from(y0 * c0 + y1 * s0));
        out.write(row_base + d1, E::cast_from(y1 * c1 + y0 * s1));
    }
}

fn launch_rms_norm_rope(
    x: CubeTensor,
    scale: CubeTensor,
    cos: CubeTensor,
    sin_signed: CubeTensor,
    eps: f32,
) -> CubeTensor {
    let x = into_contiguous(x);
    let scale = into_contiguous(scale);
    let cos = into_contiguous(cos);
    let sin_signed = into_contiguous(sin_signed);

    let shape = x.meta.shape().clone();
    let dims = shape.as_slice();
    let seq_len = dims[2];
    let head_dim = dims[3];
    let total_rows = dims[0] * dims[1] * seq_len;

    let out = empty_device_dtype(x.client.clone(), x.device.clone(), shape, x.dtype);
    if total_rows == 0 || head_dim == 0 {
        return out;
    }

    let cube_dim = CubeDim::new(&x.client, total_rows);
    let cube_count = calculate_cube_count_elemwise(&x.client, total_rows, cube_dim);
    let addr = x.required_address_type().max(out.required_address_type());
    let dtype = x.dtype;

    unsafe {
        rms_norm_rope_kernel::launch_unchecked(
            &out.client,
            cube_count,
            cube_dim,
            addr,
            x.into_linear_view(),
            scale.into_linear_view(),
            cos.into_linear_view(),
            sin_signed.into_linear_view(),
            out.clone().into_linear_view(),
            total_rows,
            seq_len,
            head_dim,
            eps,
            dtype_to_storage_type(dtype),
        );
    }

    out
}

#[derive(Debug)]
struct FusedRmsNormRopeOp {
    x: TensorIr,
    scale: TensorIr,
    cos: TensorIr,
    sin_signed: TensorIr,
    out: TensorIr,
    eps: f32,
}

impl Operation<CubeFusionRt> for FusedRmsNormRopeOp {
    fn execute(&self, handles: &mut HandleContainer<CubeFusionHandle>) -> Result<(), ExecutionError> {
        let x = handles.get_float_tensor::<CubeBackend>(&self.x);
        let scale = handles.get_float_tensor::<CubeBackend>(&self.scale);
        let cos = handles.get_float_tensor::<CubeBackend>(&self.cos);
        let sin_signed = handles.get_float_tensor::<CubeBackend>(&self.sin_signed);
        let out = launch_rms_norm_rope(x, scale, cos, sin_signed, self.eps);
        handles.register_float_tensor::<CubeBackend>(&self.out.id, out);
        Ok(())
    }
}

/// Fused `RMSNorm` + `FIS-RoPE` on `[B, H, L, D]`.
/// Falls back to standard Burn ops when fused kernels are disabled or on non-Cube backends.
pub fn rms_norm_rope_4d_checked(
    x: Tensor<4>,
    scale: Tensor<1>,
    cos: Tensor<4>,
    sin_signed: Tensor<4>,
    eps: f64,
) -> Tensor<4> {
    if !fused_kernels_enabled() {
        return rms_norm_rope_4d_unfused(x, scale, cos, sin_signed, eps);
    }

    let Ok(x_ft) = x.clone().try_into_primitive::<Cube>() else {
        return rms_norm_rope_4d_unfused(x, scale, cos, sin_signed, eps);
    };
    let Ok(scale_ft) = scale.clone().try_into_primitive::<Cube>() else {
        return rms_norm_rope_4d_unfused(x, scale, cos, sin_signed, eps);
    };
    let Ok(cos_ft) = cos.clone().try_into_primitive::<Cube>() else {
        return rms_norm_rope_4d_unfused(x, scale, cos, sin_signed, eps);
    };
    let Ok(sin_ft) = sin_signed.clone().try_into_primitive::<Cube>() else {
        return rms_norm_rope_4d_unfused(x, scale, cos, sin_signed, eps);
    };

    let client = x_ft.client.clone();
    let out_shape = x_ft.shape.clone();
    let out_dtype = x_ft.dtype;

    let x_ir = x_ft.into_ir();
    let scale_ir = scale_ft.into_ir();
    let cos_ir = cos_ft.into_ir();
    let sin_ir = sin_ft.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, out_dtype);

    let op = FusedRmsNormRopeOp {
        x: x_ir.clone(),
        scale: scale_ir.clone(),
        cos: cos_ir.clone(),
        sin_signed: sin_ir.clone(),
        out: out_ir.clone(),
        eps: eps as f32,
    };

    let repr = OperationIr::Custom(CustomOpIr {
        id: "deformator_fused_rms_norm_rope_4d".to_string(),
        inputs: vec![x_ir, scale_ir, cos_ir, sin_ir],
        outputs: vec![out_ir],
        scalars: vec![],
    });

    let mut outputs = client.register(StreamId::current(), repr, op);
    let out_ft = outputs.pop().expect("fused_rms_norm_rope_4d output");

    Tensor::from_primitive::<Cube>(out_ft)
}

fn rms_norm_rope_4d_unfused(
    x: Tensor<4>,
    scale: Tensor<1>,
    cos: Tensor<4>,
    sin_signed: Tensor<4>,
    eps: f64,
) -> Tensor<4> {
    let orig_dtype = x.dtype();
    let [b, h, l, d] = x.dims();
    let xf = x.cast(DType::F32);
    let mean_sq = xf.clone().powi_scalar(2).mean_dim(3);
    let normed = (xf / (mean_sq + eps).sqrt()).cast(orig_dtype) * scale.reshape([1, 1, 1, d]);
    let swapped = normed
        .clone()
        .reshape([b, h, l, d / 2, 2])
        .flip([4])
        .reshape([b, h, l, d]);
    normed * cos + swapped * sin_signed
}

// ============================================================================
// Kernel 2: Fused GroupNorm(1, C) (fp32) + Affine + Optional SiLU on [N, C, T]
// ============================================================================

const GN_THREADS: u32 = 256;

#[cube(launch_unchecked, address_type = "dynamic")]
fn group_norm1_kernel<E: Float>(
    x: LinearView<'_, E>,
    weight: LinearView<'_, E>,
    bias: LinearView<'_, E>,
    mut out: LinearViewMut<'_, E>,
    ct_len: usize,
    t_len: usize,
    eps: f32,
    #[comptime] apply_silu: bool,
    #[define(E)] _dtype: ElemType,
) {
    let n = CUBE_POS_X as usize;
    let tid = UNIT_POS_X as usize;
    let stride = CUBE_DIM_X as usize;
    let base = n * ct_len;

    let mut smem = Shared::<[f32]>::new_slice(256usize);

    // Pass 1: parallel sum for mean in fp32
    let mut local_sum = 0.0f32;
    let mut idx = tid;
    while idx < ct_len {
        local_sum += f32::cast_from(x.read(base + idx));
        idx += stride;
    }
    smem[tid] = local_sum;
    sync_cube();

    let mut half = stride / 2;
    while half > 0 {
        if tid < half {
            smem[tid] += smem[tid + half];
        }
        sync_cube();
        half /= 2;
    }
    let mean = smem[0] / f32::cast_from(ct_len);
    sync_cube();

    // Pass 2: parallel sum of squared deviations for variance in fp32
    let mut local_var = 0.0f32;
    idx = tid;
    while idx < ct_len {
        let diff = f32::cast_from(x.read(base + idx)) - mean;
        local_var += diff * diff;
        idx += stride;
    }
    smem[tid] = local_var;
    sync_cube();

    half = stride / 2;
    while half > 0 {
        if tid < half {
            smem[tid] += smem[tid + half];
        }
        sync_cube();
        half /= 2;
    }
    let inv_std = 1.0f32 / f32::sqrt(smem[0] / f32::cast_from(ct_len) + eps);

    // Pass 3: normalize + affine + optional SiLU
    idx = tid;
    while idx < ct_len {
        let c = idx / t_len;
        let norm = (f32::cast_from(x.read(base + idx)) - mean) * inv_std;
        let mut y = norm * f32::cast_from(weight.read(c)) + f32::cast_from(bias.read(c));
        if comptime!(apply_silu) {
            y = y / (1.0f32 + f32::exp(-y));
        }
        out.write(base + idx, E::cast_from(y));
        idx += stride;
    }
}

fn launch_group_norm1(
    x: CubeTensor,
    weight: CubeTensor,
    bias: CubeTensor,
    eps: f32,
    apply_silu: bool,
) -> CubeTensor {
    let x = into_contiguous(x);
    let weight = into_contiguous(weight);
    let bias = into_contiguous(bias);

    let shape = x.meta.shape().clone();
    let dims = shape.as_slice();
    let n = dims[0];
    let c = dims[1];
    let t_len = dims[2];
    let ct_len = c * t_len;

    let out = empty_device_dtype(x.client.clone(), x.device.clone(), shape, x.dtype);
    if n == 0 || ct_len == 0 {
        return out;
    }

    let cube_dim = CubeDim::new_1d(GN_THREADS);
    let cube_count = CubeCount::new_1d(n as u32);
    let addr = x.required_address_type().max(out.required_address_type());
    let dtype = x.dtype;

    unsafe {
        group_norm1_kernel::launch_unchecked(
            &out.client,
            cube_count,
            cube_dim,
            addr,
            x.into_linear_view(),
            weight.into_linear_view(),
            bias.into_linear_view(),
            out.clone().into_linear_view(),
            ct_len,
            t_len,
            eps,
            apply_silu,
            dtype_to_storage_type(dtype),
        );
    }

    out
}

#[derive(Debug)]
struct FusedGroupNorm1Op {
    x: TensorIr,
    weight: TensorIr,
    bias: TensorIr,
    out: TensorIr,
    eps: f32,
    apply_silu: bool,
}

impl Operation<CubeFusionRt> for FusedGroupNorm1Op {
    fn execute(&self, handles: &mut HandleContainer<CubeFusionHandle>) -> Result<(), ExecutionError> {
        let x = handles.get_float_tensor::<CubeBackend>(&self.x);
        let weight = handles.get_float_tensor::<CubeBackend>(&self.weight);
        let bias = handles.get_float_tensor::<CubeBackend>(&self.bias);
        let out = launch_group_norm1(x, weight, bias, self.eps, self.apply_silu);
        handles.register_float_tensor::<CubeBackend>(&self.out.id, out);
        Ok(())
    }
}

/// Fused `GroupNorm(1, C)` + affine + optional `SiLU` on `[N, C, T]`.
/// Falls back to standard Burn ops when fused kernels are disabled or on non-Cube backends.
pub fn group_norm1_3d_checked(
    x: Tensor<3>,
    weight: Tensor<3>,
    bias: Tensor<3>,
    eps: f64,
    apply_silu: bool,
) -> Tensor<3> {
    if !fused_kernels_enabled() {
        return group_norm1_3d_unfused(x, weight, bias, eps, apply_silu);
    }

    let Ok(x_ft) = x.clone().try_into_primitive::<Cube>() else {
        return group_norm1_3d_unfused(x, weight, bias, eps, apply_silu);
    };
    let Ok(w_ft) = weight.clone().try_into_primitive::<Cube>() else {
        return group_norm1_3d_unfused(x, weight, bias, eps, apply_silu);
    };
    let Ok(b_ft) = bias.clone().try_into_primitive::<Cube>() else {
        return group_norm1_3d_unfused(x, weight, bias, eps, apply_silu);
    };

    let client = x_ft.client.clone();
    let out_shape = x_ft.shape.clone();
    let out_dtype = x_ft.dtype;

    let x_ir = x_ft.into_ir();
    let w_ir = w_ft.into_ir();
    let b_ir = b_ft.into_ir();
    let out_ir = TensorIr::uninit(client.create_empty_handle(), out_shape, out_dtype);

    let op = FusedGroupNorm1Op {
        x: x_ir.clone(),
        weight: w_ir.clone(),
        bias: b_ir.clone(),
        out: out_ir.clone(),
        eps: eps as f32,
        apply_silu,
    };

    let repr = OperationIr::Custom(CustomOpIr {
        id: if apply_silu {
            "deformator_fused_group_norm1_silu_3d".to_string()
        } else {
            "deformator_fused_group_norm1_3d".to_string()
        },
        inputs: vec![x_ir, w_ir, b_ir],
        outputs: vec![out_ir],
        scalars: vec![],
    });

    let mut outputs = client.register(StreamId::current(), repr, op);
    let out_ft = outputs.pop().expect("fused_group_norm1_3d output");

    Tensor::from_primitive::<Cube>(out_ft)
}

fn group_norm1_3d_unfused(
    x: Tensor<3>,
    weight: Tensor<3>,
    bias: Tensor<3>,
    eps: f64,
    apply_silu: bool,
) -> Tensor<3> {
    let orig_dtype = x.dtype();
    let [n, c, t] = x.dims();
    let xf = x.cast(DType::F32);
    let flat = xf.reshape([n, c * t]);
    let mean = flat.clone().mean_dim(1);
    let centered = flat - mean;
    let var = centered.clone().powi_scalar(2).mean_dim(1);
    let norm = centered / (var + eps).sqrt();
    let y = norm.reshape([n, c, t]).cast(orig_dtype) * weight + bias;
    if apply_silu {
        burn::tensor::activation::silu(y)
    } else {
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::{Device, TensorCreationOptions, TensorData};

    #[test]
    fn fused_rms_norm_rope_matches_unfused() {
        let device = Device::default();
        let b = 2;
        let h = 4;
        let l = 16;
        let d = 64;

        let x_data: Vec<f32> = (0..(b * h * l * d))
            .map(|i| ((i as f32) * 0.017).sin() * 1.5)
            .collect();
        let s_data: Vec<f32> = (0..d)
            .map(|i| 0.8 + 0.4 * ((i as f32) * 0.1).cos())
            .collect();
        let c_data: Vec<f32> = (0..(l * d)).map(|i| ((i as f32) * 0.03).cos()).collect();
        let sn_data: Vec<f32> = (0..(l * d))
            .map(|i| {
                let v = ((i as f32) * 0.03).sin();
                if i % 2 == 0 { -v } else { v }
            })
            .collect();

        let opts = TensorCreationOptions::new(device).with_dtype(DType::F32);
        let x = Tensor::<4>::from_data(TensorData::new(x_data, [b, h, l, d]), opts.clone());
        let scale = Tensor::<1>::from_data(TensorData::new(s_data, [d]), opts.clone());
        let cos = Tensor::<4>::from_data(TensorData::new(c_data, [1, 1, l, d]), opts.clone());
        let sin_s = Tensor::<4>::from_data(TensorData::new(sn_data, [1, 1, l, d]), opts);

        set_fused_kernels_enabled(true);
        let y_fused =
            rms_norm_rope_4d_checked(x.clone(), scale.clone(), cos.clone(), sin_s.clone(), 1e-6);
        let y_ref = rms_norm_rope_4d_unfused(x, scale, cos, sin_s, 1e-6);

        let a: Vec<f32> = y_fused.into_data().try_to_vec().unwrap();
        let b_v: Vec<f32> = y_ref.into_data().try_to_vec().unwrap();
        let max_diff = a
            .iter()
            .zip(b_v.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "RMSNorm+RoPE max_diff={max_diff}");
    }

    #[test]
    fn fused_group_norm1_silu_matches_unfused() {
        let device = Device::default();
        let n = 8;
        let c = 32;
        let t = 45;

        let x_data: Vec<f32> = (0..(n * c * t))
            .map(|i| ((i as f32) * 0.023).cos() * 2.0 + 0.3)
            .collect();
        let w_data: Vec<f32> = (0..c)
            .map(|i| 0.5 + 0.3 * ((i as f32) * 0.2).sin())
            .collect();
        let b_data: Vec<f32> = (0..c)
            .map(|i| -0.1 + 0.2 * ((i as f32) * 0.15).cos())
            .collect();

        let opts = TensorCreationOptions::new(device).with_dtype(DType::F32);
        let x = Tensor::<3>::from_data(TensorData::new(x_data, [n, c, t]), opts.clone());
        let w = Tensor::<3>::from_data(TensorData::new(w_data, [1, c, 1]), opts.clone());
        let b = Tensor::<3>::from_data(TensorData::new(b_data, [1, c, 1]), opts);

        set_fused_kernels_enabled(true);
        for apply_silu in [false, true] {
            let y_fused = group_norm1_3d_checked(x.clone(), w.clone(), b.clone(), 1e-5, apply_silu);
            let y_ref = group_norm1_3d_unfused(x.clone(), w.clone(), b.clone(), 1e-5, apply_silu);

            let a: Vec<f32> = y_fused.into_data().try_to_vec().unwrap();
            let b_v: Vec<f32> = y_ref.into_data().try_to_vec().unwrap();
            let max_diff = a
                .iter()
                .zip(b_v.iter())
                .map(|(u, v)| (u - v).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "GroupNorm1(silu={apply_silu}) max_diff={max_diff}"
            );
        }
    }
}
