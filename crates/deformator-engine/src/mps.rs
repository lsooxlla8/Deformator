//! Native Apple `MPSGraph` (Metal Performance Shaders Graph) backend for macOS Apple Silicon.
//!
//! Zero external runtime dependencies: links directly against Apple's built-in
//! `MetalPerformanceShadersGraph.framework`, executing DeFormer's encoder, axial attention
//! (via Apple's native FlashAttention `scaledDotProductAttention`), shared 4-stem batched
//! decoder, and per-slot readout in Unified Memory with zero autotune stall.

use std::ffi::{CString, c_char, c_int, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};

use deformator_pt::{DeFormerCheckpoint, DeFormerConfig, band_padding, band_sizes, pick_num_heads};
use half::{bf16, f16};
use serde_json::json;

use crate::{EngineError, Precision, RenderStage};

#[repr(C)]
struct MpsWeightEntry {
    name: *const c_char,
    data: *const c_void,
    byte_len: usize,
    dtype: c_int, // 0 = f32, 1 = f16, 2 = bf16
    ndim: c_int,
    shape: [i64; 5],
}

type MpsStageCallback = extern "C" fn(*mut c_void, c_int, c_int, c_int, c_int, c_int);

unsafe extern "C" {
    fn deformer_mps_create(
        config_json: *const c_char,
        precision: c_int,
        weights: *const MpsWeightEntry,
        num_weights: usize,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> *mut c_void;

    fn deformer_mps_forward(
        handle: *mut c_void,
        spec_in_f32: *const f32,
        n_freq: c_int,
        n_time: c_int,
        active_slots: *const c_int,
        num_active_slots: c_int,
        spec_out_f32: *mut f32,
        cancel_flag: *const c_int,
        cb: Option<MpsStageCallback>,
        cb_user_data: *mut c_void,
        err_buf: *mut c_char,
        err_buf_len: usize,
    ) -> c_int;

    fn deformer_mps_destroy(handle: *mut c_void);
}

pub struct MpsDeFormer {
    handle: *mut c_void,
    sources: Vec<String>,
}

// SAFETY: `MpsDeFormerHandle` holds thread-safe `MTLDevice`, `MTLCommandQueue`, and compiled
// immutable `MPSGraphExecutable`s; callers serialize access via `&DeFormerModel` / Mutex.
unsafe impl Send for MpsDeFormer {}
unsafe impl Sync for MpsDeFormer {}

impl Drop for MpsDeFormer {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { deformer_mps_destroy(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

fn precision_code(p: Precision) -> c_int {
    match p {
        Precision::F32 => 0,
        Precision::F16 => 1,
        Precision::BF16 => 2,
    }
}

fn encode_f32_bytes(vals: &[f32], dtype_code: c_int) -> Vec<u8> {
    match dtype_code {
        1 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            out
        }
        2 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&bf16::from_f32(v).to_le_bytes());
            }
            out
        }
        _ => {
            let mut out = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                out.extend_from_slice(&v.to_le_bytes());
            }
            out
        }
    }
}

fn is_linear_weight(name: &str) -> bool {
    name.ends_with(".qkv.weight")
        || name.ends_with(".out.weight")
        || name.ends_with(".mlp.0.weight")
        || name.ends_with(".mlp.2.weight")
        || name.ends_with(".proj.weight")
        || name == "bottleneck.expand.weight"
        || name == "bottleneck.contract.weight"
}

fn is_layernorm_param(name: &str) -> bool {
    name.ends_with(".norm.weight") || name.ends_with(".norm.bias")
}

fn build_rope_tables(
    head_dim: usize,
    n_streams: usize,
    n_tokens: usize,
) -> (Vec<f32>, Vec<f32>, usize) {
    let axis_dim = head_dim / 2;
    let half_axis = axis_dim / 2;
    let max_period = 10000.0_f64;
    let inv_freq: Vec<f64> = (0..half_axis)
        .map(|j| 1.0 / max_period.powf((2 * j) as f64 / axis_dim as f64))
        .collect();

    let seq_len = n_streams * n_tokens;
    let mut cos_vec = Vec::with_capacity(seq_len * head_dim);
    let mut sin_signed = Vec::with_capacity(seq_len * head_dim);

    for s in 0..n_streams {
        for t in 0..n_tokens {
            let flat = (s * n_tokens + t) as f64;
            let tok = t as f64;
            for &inv in &inv_freq {
                let a = flat * inv;
                let c = a.cos() as f32;
                let sn = a.sin() as f32;
                cos_vec.push(c);
                cos_vec.push(c);
                sin_signed.push(-sn);
                sin_signed.push(sn);
            }
            for &inv in &inv_freq {
                let a = tok * inv;
                let c = a.cos() as f32;
                let sn = a.sin() as f32;
                cos_vec.push(c);
                cos_vec.push(c);
                sin_signed.push(-sn);
                sin_signed.push(sn);
            }
        }
    }
    (cos_vec, sin_signed, seq_len)
}

impl MpsDeFormer {
    pub fn from_checkpoint(
        ckpt: &mut DeFormerCheckpoint,
        cfg: &DeFormerConfig,
        precision: Precision,
    ) -> Result<Self, EngineError> {
        let pcode = precision_code(precision);
        let n_freq = cfg.nfft / 2 + 1;
        let (_latent_fr, n_time) = cfg.latent_shape();
        let bands = cfg.bands();
        let dims = &cfg.dims;
        let n_levels = dims.len() - 1;

        // Precompute exact per-level band geometry so Objective-C mirrors `deformator-pt` bit-for-bit.
        let mut level_cfgs = Vec::with_capacity(n_levels);
        let mut cur_freq = n_freq;
        let mut c_in = 2 * cfg.audio_channels;
        for lv in 0..n_levels {
            let c_out = dims[lv + 1];
            let ratios: Vec<f64> = bands.iter().map(|b| b.ratio).collect();
            let sizes_in = band_sizes(cur_freq, &ratios);
            let mut sizes_after = Vec::with_capacity(bands.len());
            let mut pads_before = Vec::with_capacity(bands.len());
            let mut pads_after = Vec::with_capacity(bands.len());
            let mut hiddens = Vec::with_capacity(bands.len());

            for (bi, spec) in bands.iter().enumerate() {
                let f_in = sizes_in[bi];
                let (pb, pa) = band_padding(f_in, spec.stride, spec.kernel);
                let f_out = (f_in + pb + pa - spec.kernel) / spec.stride + 1;
                sizes_after.push(f_out);
                pads_before.push(pb);
                pads_after.push(pa);
                hiddens.push((c_out as f64 / cfg.band_compress[bi]) as usize);
            }
            let fr_out: usize = sizes_after.iter().sum();

            // Read merge kernel width from checkpoint metadata
            let merge_meta = ckpt.tensors.get(&format!("encoder.{lv}.merge.weight")).ok_or_else(
                || EngineError::InvalidInput(format!("missing encoder.{lv}.merge.weight")),
            )?;
            let merge_pad = (merge_meta.shape[2] - 1) / 2;

            let bands_json: Vec<_> = bands
                .iter()
                .map(|b| json!({ "stride": b.stride, "kernel": b.kernel }))
                .collect();

            level_cfgs.push(json!({
                "c_in": c_in,
                "c_out": c_out,
                "fr_in": cur_freq,
                "fr_out": fr_out,
                "merge_pad": merge_pad,
                "fusion_heads": pick_num_heads(c_out, 64),
                "bands": bands_json,
                "sizes_in": sizes_in,
                "sizes_after": sizes_after,
                "pads_before": pads_before,
                "pads_after": pads_after,
                "depths": cfg.band_depths,
                "hiddens": hiddens,
            }));
            cur_freq = fr_out;
            c_in = c_out;
        }

        let fr_last = cur_freq;
        let c_last = *dims.last().unwrap();
        let n_slots = cfg.sources.len();
        let slot_heads = pick_num_heads(cfg.slot_width, 64);

        let config_json = json!({
            "audio_channels": cfg.audio_channels,
            "n_freq": n_freq,
            "n_time": n_time,
            "conv_kernel": cfg.conv_kernel,
            "n_slots": n_slots,
            "slot_width": cfg.slot_width,
            "slot_heads": slot_heads,
            "n_layers": cfg.n_demix_layers,
            "c_last": c_last,
            "fr_last": fr_last,
            "levels": level_cfgs,
        })
        .to_string();

        // Collect all checkpoint tensors + precomputed RoPE tables into owned byte buffers.
        let names: Vec<String> = ckpt.tensors.keys().cloned().collect();
        let mut owned_names: Vec<CString> = Vec::with_capacity(names.len() + 16);
        let mut owned_bytes: Vec<Vec<u8>> = Vec::with_capacity(names.len() + 16);
        let mut entry_meta: Vec<(c_int, c_int, [i64; 5])> = Vec::with_capacity(names.len() + 16);

        for name in &names {
            let (raw_f32, tshape) = ckpt.read_tensor_f32(name)?;
            let mut shape = [0i64; 5];

            let (data_f32, ndim) = if is_linear_weight(name) && tshape.len() == 2 {
                // Transpose [Cout, Cin] -> [Cin, Cout] for direct `mps_linear` matmul
                let rows = tshape[0];
                let cols = tshape[1];
                let mut tr = vec![0.0f32; rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        tr[c * rows + r] = raw_f32[r * cols + c];
                    }
                }
                shape[0] = cols as i64;
                shape[1] = rows as i64;
                (tr, 2)
            } else {
                for (i, &d) in tshape.iter().take(5).enumerate() {
                    shape[i] = d as i64;
                }
                (raw_f32, tshape.len() as c_int)
            };

            let dt = if is_layernorm_param(name) { 0 } else { pcode };
            owned_names.push(CString::new(name.as_str()).unwrap());
            owned_bytes.push(encode_f32_bytes(&data_f32, dt));
            entry_meta.push((dt, ndim, shape));
        }

        // Helper to register a precomputed FIS-RoPE (cos, sin_signed) pair
        let mut push_rope = |key: &str, head_dim: usize, n_streams: usize, n_tokens: usize| {
            let (cos_v, sin_v, seq_len) = build_rope_tables(head_dim, n_streams, n_tokens);
            let shape = [1i64, 1, seq_len as i64, head_dim as i64, 0];
            for (suffix, vals) in [("cos", cos_v), ("sin", sin_v)] {
                owned_names.push(CString::new(format!("__rope.{key}.{suffix}")).unwrap());
                owned_bytes.push(encode_f32_bytes(&vals, pcode));
                entry_meta.push((pcode, 4, shape));
            }
        };

        let slot_dh = cfg.slot_width / slot_heads;
        push_rope("demix_time", slot_dh, n_slots, n_time);
        push_rope("demix_freq", slot_dh, n_slots, fr_last);
        for stage in 0..n_levels {
            let lv_idx = n_levels - 1 - stage;
            let lc = dims[lv_idx + 1];
            let f_heads = pick_num_heads(lc, 64);
            push_rope(&format!("fusion_{stage}"), lc / f_heads, 2, n_time);
        }

        let entries: Vec<MpsWeightEntry> = (0..owned_names.len())
            .map(|i| MpsWeightEntry {
                name: owned_names[i].as_ptr(),
                data: owned_bytes[i].as_ptr() as *const c_void,
                byte_len: owned_bytes[i].len(),
                dtype: entry_meta[i].0,
                ndim: entry_meta[i].1,
                shape: entry_meta[i].2,
            })
            .collect();

        let cfg_c = CString::new(config_json).unwrap();
        let mut err_buf = vec![0i8; 1024];
        let handle = unsafe {
            deformer_mps_create(
                cfg_c.as_ptr(),
                pcode,
                entries.as_ptr(),
                entries.len(),
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if handle.is_null() {
            let msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(EngineError::Runtime(msg));
        }

        Ok(Self {
            handle,
            sources: cfg.sources.clone(),
        })
    }

    pub fn forward_spec<F>(
        &self,
        spec_in_f32: &[f32],
        n_freq: usize,
        n_time: usize,
        active_slots: &[usize],
        cancel: Option<&AtomicBool>,
        mut on_stage: F,
    ) -> Result<Vec<f32>, EngineError>
    where
        F: FnMut(RenderStage),
    {
        struct CbCtx<'a, F: FnMut(RenderStage)> {
            sources: &'a [String],
            n_time: usize,
            cancel: Option<&'a AtomicBool>,
            cancel_i32: &'a AtomicI32,
            on_stage: &'a mut F,
        }

        extern "C" fn trampoline<F: FnMut(RenderStage)>(
            user_data: *mut c_void,
            kind: c_int,
            a: c_int,
            b: c_int,
            c: c_int,
            d: c_int,
        ) {
            let ctx = unsafe { &mut *(user_data as *mut CbCtx<'_, F>) };
            if ctx.cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
                ctx.cancel_i32.store(1, Ordering::Relaxed);
            }
            match kind {
                1 => (ctx.on_stage)(RenderStage::Encoder {
                    level: a as usize,
                    total_levels: b as usize,
                    channels: c as usize,
                    freq_bins: d as usize,
                }),
                2 => (ctx.on_stage)(RenderStage::DeMix {
                    layer: a as usize,
                    total_layers: b as usize,
                    fr: c as usize,
                    t: ctx.n_time,
                    slot_width: d as usize,
                }),
                3 => {
                    let slot_idx = a as usize;
                    let slot_name = ctx
                        .sources
                        .get(slot_idx)
                        .cloned()
                        .unwrap_or_else(|| format!("slot_{slot_idx}"));
                    (ctx.on_stage)(RenderStage::DecodeSlot {
                        slot_idx,
                        slot_name,
                        done_slots: b as usize,
                        total_slots: c as usize,
                        stage: 1,
                        total_stages: d as usize,
                    });
                }
                _ => {}
            }
        }

        let slots_i32: Vec<c_int> = active_slots.iter().map(|&s| s as c_int).collect();
        let mut out = vec![0.0f32; active_slots.len() * spec_in_f32.len()];
        let mut err_buf = vec![0i8; 1024];

        let cancel_i32 = AtomicI32::new(if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) {
            1
        } else {
            0
        });
        let mut cb_ctx = CbCtx {
            sources: &self.sources,
            n_time,
            cancel,
            cancel_i32: &cancel_i32,
            on_stage: &mut on_stage,
        };

        let rc = unsafe {
            deformer_mps_forward(
                self.handle,
                spec_in_f32.as_ptr(),
                n_freq as c_int,
                n_time as c_int,
                slots_i32.as_ptr(),
                slots_i32.len() as c_int,
                out.as_mut_ptr(),
                cancel_i32.as_ptr() as *const c_int,
                Some(trampoline::<F>),
                (&mut cb_ctx as *mut CbCtx<'_, F>) as *mut c_void,
                err_buf.as_mut_ptr() as *mut c_char,
                err_buf.len(),
            )
        };
        if cancel.is_some_and(|f| f.load(Ordering::Relaxed)) || rc == 2 {
            return Err(EngineError::Cancelled);
        }
        if rc != 0 {
            let msg = unsafe {
                std::ffi::CStr::from_ptr(err_buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned()
            };
            return Err(EngineError::Runtime(msg));
        }
        Ok(out)
    }
}
