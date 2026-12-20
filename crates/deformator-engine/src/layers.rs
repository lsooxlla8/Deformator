use burn::tensor::activation::{gelu, softmax};
use burn::tensor::module::{attention, layer_norm, linear};
use burn::tensor::ops::AttentionModuleOptions;
use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};
use deformator_pt::pick_num_heads;

use crate::EngineError;
use crate::weights::WeightLoader;

/// RMS normalization over the last axis computed in fp32 (`deformer/model/layers.py:RMSNorm`).
pub struct RmsNorm {
    scale: Tensor<1>,
    eps: f64,
}

impl RmsNorm {
    pub fn load(loader: &mut WeightLoader<'_>, prefix: &str) -> Result<Self, EngineError> {
        Ok(Self {
            scale: loader.load_1d(&format!("{prefix}.scale"))?,
            eps: 1e-6,
        })
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<4> {
        let orig_dtype = x.dtype();
        let xf = x.cast(DType::F32);
        let mean_sq = xf.clone().powi_scalar(2).mean_dim(3);
        let normed = xf / (mean_sq + self.eps).sqrt();
        let scale = self.scale.clone().reshape([1, 1, 1, self.scale.dims()[0]]);
        normed.cast(orig_dtype) * scale
    }
}

/// Precomputed 2-axis FIS-RoPE tables `(cos, sin_signed)` of shape `[1, 1, L, head_dim]`.
/// `sin_signed` stores `-sin` at even indices and `+sin` at odd indices so rotation is a
/// single fusable `x * cos + x.reshape([.., D/2, 2]).flip([4]).reshape([.., D]) * sin_signed`
/// with zero `slice` or `Tensor::cat` allocations.
pub struct RotaryCache {
    cos: Tensor<4>,
    sin_signed: Tensor<4>,
    head_dim: usize,
}

impl RotaryCache {
    pub fn new(
        head_dim: usize,
        n_streams: usize,
        n_tokens: usize,
        device: &Device,
        dtype: DType,
    ) -> Self {
        let axis_dim = head_dim / 2;
        assert!(axis_dim * 2 == head_dim && axis_dim % 2 == 0);
        let half_axis = axis_dim / 2;
        let max_period = 10000.0_f64;

        let inv_freq: Vec<f64> = (0..half_axis)
            .map(|j| 1.0 / max_period.powf((2 * j) as f64 / axis_dim as f64))
            .collect();

        let seq_len = n_streams * n_tokens;
        let mut cos_vec = Vec::with_capacity(seq_len * head_dim);
        let mut sin_signed_vec = Vec::with_capacity(seq_len * head_dim);

        for s in 0..n_streams {
            for t in 0..n_tokens {
                let flat = (s * n_tokens + t) as f64;
                let tok = t as f64;
                // Axis 0: flat position (interleaved pairs)
                for &inv in &inv_freq {
                    let a = flat * inv;
                    let c = a.cos() as f32;
                    let sn = a.sin() as f32;
                    cos_vec.push(c);
                    cos_vec.push(c);
                    sin_signed_vec.push(-sn);
                    sin_signed_vec.push(sn);
                }
                // Axis 1: in-stream token position (interleaved pairs)
                for &inv in &inv_freq {
                    let a = tok * inv;
                    let c = a.cos() as f32;
                    let sn = a.sin() as f32;
                    cos_vec.push(c);
                    cos_vec.push(c);
                    sin_signed_vec.push(-sn);
                    sin_signed_vec.push(sn);
                }
            }
        }

        let opts = TensorCreationOptions::new(device.clone()).with_dtype(dtype);
        let cos = Tensor::<4>::from_data(TensorData::new(cos_vec, [1, 1, seq_len, head_dim]), opts.clone());
        let sin_signed = Tensor::<4>::from_data(
            TensorData::new(sin_signed_vec, [1, 1, seq_len, head_dim]),
            opts,
        );

        Self {
            cos,
            sin_signed,
            head_dim,
        }
    }

    /// Rotate adjacent channel pairs of `x [B, H, L, head_dim]`:
    /// `(x0, x1) -> (x0 * cos - x1 * sin, x1 * cos + x0 * sin)` using fusable `flip([4])`
    /// with zero slice/cat copies.
    pub fn rotate(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, h, l, d] = x.dims();
        debug_assert_eq!(d, self.head_dim);
        let swapped = x
            .clone()
            .reshape([b, h, l, d / 2, 2])
            .flip([4])
            .reshape([b, h, l, d]);
        x * self.cos.clone() + swapped * self.sin_signed.clone()
    }
}

pub struct FeedForward {
    w1: Tensor<2>,
    b1: Tensor<1>,
    w2: Tensor<2>,
    b2: Tensor<1>,
}

impl FeedForward {
    pub fn load(loader: &mut WeightLoader<'_>, prefix: &str) -> Result<Self, EngineError> {
        Ok(Self {
            w1: loader.load_linear_weight(&format!("{prefix}.0.weight"))?,
            b1: loader.load_1d(&format!("{prefix}.0.bias"))?,
            w2: loader.load_linear_weight(&format!("{prefix}.2.weight"))?,
            b2: loader.load_1d(&format!("{prefix}.2.bias"))?,
        })
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let h = gelu(linear(x, self.w1.clone(), Some(self.b1.clone())));
        linear(h, self.w2.clone(), Some(self.b2.clone()))
    }
}

pub struct JointAttention {
    num_heads: usize,
    head_dim: usize,
    qkv_w: Tensor<2>,
    qkv_b: Tensor<1>,
    out_w: Tensor<2>,
    out_b: Tensor<1>,
    q_norm: RmsNorm,
    k_norm: RmsNorm,
    rope: RotaryCache,
}

impl JointAttention {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        dim: usize,
        n_streams: usize,
        n_tokens: usize,
    ) -> Result<Self, EngineError> {
        let num_heads = pick_num_heads(dim, 64);
        let head_dim = dim / num_heads;
        let rope = RotaryCache::new(head_dim, n_streams, n_tokens, loader.device(), loader.dtype());
        Ok(Self {
            num_heads,
            head_dim,
            qkv_w: loader.load_linear_weight(&format!("{prefix}.qkv.weight"))?,
            qkv_b: loader.load_1d(&format!("{prefix}.qkv.bias"))?,
            out_w: loader.load_linear_weight(&format!("{prefix}.out.weight"))?,
            out_b: loader.load_1d(&format!("{prefix}.out.bias"))?,
            q_norm: RmsNorm::load(loader, &format!("{prefix}.q_norm"))?,
            k_norm: RmsNorm::load(loader, &format!("{prefix}.k_norm"))?,
            rope,
        })
    }

    /// `x [B, L, C] -> [B, L, C]` with 64-aligned FlashAttention (Tensor Cores / Metal SIMD)
    /// in FP16/BF16 and hang-free Q-tiled matmul SDPA in FP32.
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, l, c] = x.dims();
        let h = self.num_heads;
        let dh = self.head_dim;
        let is_f32 = matches!(x.dtype(), DType::F32 | DType::F64);
        let device = x.device();

        // Size micro-batches for high GPU occupancy while keeping VRAM strictly bounded
        // (well inside 8 GB RTX 4060 Ti VRAM without PCIe spillover).
        // Prefer an exact divisor of `b` (e.g. 186 -> 31, 174 -> 29) so CubeCL only
        // compiles & autotunes ONE batch shape instead of two!
        let elem_bytes = if is_f32 { 4usize } else { 2usize };
        let qkv_per_b = (l * 3 * c * elem_bytes).max(1);
        let max_chunk = if is_f32 {
            let q_tile = l.min(256);
            let score_per_b = (h * q_tile * l * 4).max(1);
            let by_score = (64 * 1024 * 1024) / score_per_b;
            let by_qkv = (128 * 1024 * 1024) / qkv_per_b;
            by_score.min(by_qkv).clamp(1, 32)
        } else {
            // In FP16/BF16 FlashAttention uses O(L) VRAM — use large batches for high GPU occupancy!
            ((240 * 1024 * 1024) / qkv_per_b).clamp(1, 128)
        };
        let chunk_b = pick_even_chunk(b, max_chunk);

        if b <= chunk_b {
            return self.forward_chunk(x, b, l, c, h, dh, is_f32);
        }

        let mut chunks = Vec::with_capacity(b.div_ceil(chunk_b));
        let mut start = 0;
        while start < b {
            let end = (start + chunk_b).min(b);
            let sub = x.clone().slice([start..end, 0..l, 0..c]);
            chunks.push(self.forward_chunk(sub, end - start, l, c, h, dh, is_f32));
            // Flush lazy fusion queue in FP32 so intermediate buffers are freed immediately.
            if is_f32 {
                let _ = device.sync();
            }
            start = end;
        }
        let out = Tensor::cat(chunks, 0);
        let _ = device.sync();
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_chunk(
        &self,
        x: Tensor<3>,
        b: usize,
        l: usize,
        c: usize,
        h: usize,
        dh: usize,
        is_f32: bool,
    ) -> Tensor<3> {
        let qkv = linear(x, self.qkv_w.clone(), Some(self.qkv_b.clone()))
            .reshape([b, l, 3, h, dh])
            .permute([2, 0, 3, 1, 4]); // [3, B, H, L, Dh]

        let mut parts = qkv.split(1, 0).into_iter();
        let q = parts.next().unwrap().squeeze_dim::<4>(0);
        let k = parts.next().unwrap().squeeze_dim::<4>(0);
        let v = parts.next().unwrap().squeeze_dim::<4>(0);

        let q = crate::kernels::rms_norm_rope_4d_checked(
            q,
            self.q_norm.scale.clone(),
            self.rope.cos.clone(),
            self.rope.sin_signed.clone(),
            self.q_norm.eps,
        );
        let k = crate::kernels::rms_norm_rope_4d_checked(
            k,
            self.k_norm.scale.clone(),
            self.rope.cos.clone(),
            self.rope.sin_signed.clone(),
            self.k_norm.eps,
        );

        let o = if is_f32 {
            // Bypass CubeCL FlashUnit autotune in FP32 (which can stall/TDR on DX12/Vulkan);
            // explicit Q-tiled matmul SDPA is rock-solid, memory-bounded, and -131 dB exact!
            tiled_matmul_sdpa(q, k, v, dh, 256)
        } else {
            // Align main query span to a multiple of 64 so CubeCL FlashBlackboxAccelerated
            // (Vulkan VK_KHR_cooperative_matrix Tensor Cores / Apple Metal SIMD-group matmul)
            // runs in ONE single O(L) dispatch; handle the tiny (<64) tail with direct matmul SDPA.
            let q_main = l & !63;
            if q_main == l {
                attention(q, k, v, None, None, AttentionModuleOptions::default())
            } else if q_main == 0 {
                tiled_matmul_sdpa(q, k, v, dh, l)
            } else {
                let q_head = q.clone().slice([0..b, 0..h, 0..q_main, 0..dh]);
                let o_head = attention(
                    q_head,
                    k.clone(),
                    v.clone(),
                    None,
                    None,
                    AttentionModuleOptions::default(),
                );
                let q_tail = q.slice([0..b, 0..h, q_main..l, 0..dh]);
                let o_tail = tiled_matmul_sdpa(q_tail, k, v, dh, l - q_main);
                Tensor::cat(vec![o_head, o_tail], 2)
            }
        };

        let o = o.swap_dims(1, 2).reshape([b, l, c]);
        linear(o, self.out_w.clone(), Some(self.out_b.clone()))
    }
}

/// Pick a chunk size `<= max_chunk` that divides `b` evenly when possible (eliminating
/// remainder-shape autotune stalls on DeFormer's `B = 186` -> `31` and `B = 174` -> `29`).
fn pick_even_chunk(b: usize, max_chunk: usize) -> usize {
    if b <= max_chunk {
        return b;
    }
    let min_good = (max_chunk / 2).max(1);
    for c in (min_good..=max_chunk).rev() {
        if b % c == 0 {
            return c;
        }
    }
    let n_chunks = b.div_ceil(max_chunk);
    b.div_ceil(n_chunks)
}

/// Memory-bounded Q-tiled scaled dot-product attention using standard matmul + softmax.
/// Computes softmax in fp32 for full numerical stability even when inputs are fp16/bf16.
fn tiled_matmul_sdpa(
    q: Tensor<4>,
    k: Tensor<4>,
    v: Tensor<4>,
    head_dim: usize,
    q_tile: usize,
) -> Tensor<4> {
    let [b, h, q_len, dh] = q.dims();
    let orig_dtype = q.dtype();
    let scale = (head_dim as f32).sqrt().recip();
    let kt = k.swap_dims(2, 3); // [B, H, Dh, KV]

    if q_len <= q_tile {
        let scores = q.matmul(kt) * scale;
        let probs = softmax(scores.cast(DType::F32), 3).cast(orig_dtype);
        return probs.matmul(v);
    }

    let mut outs = Vec::with_capacity(q_len.div_ceil(q_tile));
    let mut qs = 0;
    while qs < q_len {
        let qe = (qs + q_tile).min(q_len);
        let q_sub = q.clone().slice([0..b, 0..h, qs..qe, 0..dh]);
        let scores = q_sub.matmul(kt.clone()) * scale;
        let probs = softmax(scores.cast(DType::F32), 3).cast(orig_dtype);
        outs.push(probs.matmul(v.clone()));
        qs = qe;
    }
    Tensor::cat(outs, 2)
}

pub struct ResidualAttention {
    norm_w: Tensor<1>,
    norm_b: Tensor<1>,
    attn: JointAttention,
}

impl ResidualAttention {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        dim: usize,
        n_streams: usize,
        n_tokens: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            norm_w: loader.load_1d_f32(&format!("{prefix}.norm.weight"))?,
            norm_b: loader.load_1d_f32(&format!("{prefix}.norm.bias"))?,
            attn: JointAttention::load(
                loader,
                &format!("{prefix}.attn"),
                dim,
                n_streams,
                n_tokens,
            )?,
        })
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let orig = x.dtype();
        let normed = layer_norm(
            x.clone().cast(DType::F32),
            self.norm_w.clone(),
            Some(self.norm_b.clone()),
            1e-5,
        )
        .cast(orig);
        x + self.attn.forward(normed)
    }
}

pub struct ResidualMLP {
    norm_w: Tensor<1>,
    norm_b: Tensor<1>,
    mlp: FeedForward,
}

impl ResidualMLP {
    pub fn load(loader: &mut WeightLoader<'_>, prefix: &str) -> Result<Self, EngineError> {
        Ok(Self {
            norm_w: loader.load_1d_f32(&format!("{prefix}.norm.weight"))?,
            norm_b: loader.load_1d_f32(&format!("{prefix}.norm.bias"))?,
            mlp: FeedForward::load(loader, &format!("{prefix}.mlp"))?,
        })
    }

    pub fn forward<const D: usize>(&self, x: Tensor<D>) -> Tensor<D> {
        let orig = x.dtype();
        let normed = layer_norm(
            x.clone().cast(DType::F32),
            self.norm_w.clone(),
            Some(self.norm_b.clone()),
            1e-5,
        )
        .cast(orig);
        x + self.mlp.forward(normed)
    }
}
