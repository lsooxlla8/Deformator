use burn::tensor::activation::gelu;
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

/// Precomputed 2-axis FIS-RoPE tables `(cos, sin)` of shape `[1, 1, L, head_dim]`.
pub struct RotaryCache {
    cos: Tensor<4>,
    sin: Tensor<4>,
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
        let mut sin_vec = Vec::with_capacity(seq_len * head_dim);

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
                    sin_vec.push(sn);
                    sin_vec.push(sn);
                }
                // Axis 1: in-stream token position (interleaved pairs)
                for &inv in &inv_freq {
                    let a = tok * inv;
                    let c = a.cos() as f32;
                    let sn = a.sin() as f32;
                    cos_vec.push(c);
                    cos_vec.push(c);
                    sin_vec.push(sn);
                    sin_vec.push(sn);
                }
            }
        }

        let opts = TensorCreationOptions::new(device.clone()).with_dtype(dtype);
        let cos = Tensor::<4>::from_data(TensorData::new(cos_vec, [1, 1, seq_len, head_dim]), opts.clone());
        let sin = Tensor::<4>::from_data(TensorData::new(sin_vec, [1, 1, seq_len, head_dim]), opts);

        Self { cos, sin, head_dim }
    }

    /// Rotate adjacent channel pairs of `x [B, H, L, head_dim]`:
    /// `x_rot = stack((-x[..., 1::2], x[..., 0::2]), dim=-1).reshape_as(x)`
    pub fn rotate(&self, x: Tensor<4>) -> Tensor<4> {
        let [b, h, l, d] = x.dims();
        debug_assert_eq!(d, self.head_dim);
        let half_d = d / 2;
        let pairs = x.clone().reshape([b, h, l, half_d, 2]);
        let even = pairs.clone().slice([0..b, 0..h, 0..l, 0..half_d, 0..1]);
        let odd = pairs.slice([0..b, 0..h, 0..l, 0..half_d, 1..2]);
        let x_rot = Tensor::cat(vec![odd.neg(), even], 4).reshape([b, h, l, d]);
        x * self.cos.clone() + x_rot * self.sin.clone()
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

    /// `x [B, L, C] -> [B, L, C]` using memory-bounded micro-batched + Q-tiled SDPA.
    ///
    /// Because DeFormer's sequence lengths (`L = 2088, 2232, 348`) are not multiples of
    /// standard FlashAttention tile sizes, backends may fall back to materialized `Q @ K^T`.
    /// Tiling Q along the query axis (`Q_TILE = 256` when `L > 512`) and adapting `chunk_b`
    /// caps peak attention VRAM at <= 96 MB with zero extra FLOPs and bit-exact output!
    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let [b, l, c] = x.dims();
        let h = self.num_heads;
        let dh = self.head_dim;

        let q_tile = if l > 512 { 256 } else { l };
        // Budget <= 96 MB of fp32 score scratchpad per micro-batch.
        const MAX_SCORE_ELEMS: usize = 24 * 1024 * 1024;
        let per_batch_elems = (h * q_tile * l).max(1);
        let chunk_b = (MAX_SCORE_ELEMS / per_batch_elems).clamp(1, 64);

        if b <= chunk_b {
            return self.forward_chunk(x, b, l, c, h, dh, q_tile);
        }

        let mut chunks = Vec::with_capacity(b.div_ceil(chunk_b));
        let mut start = 0;
        while start < b {
            let end = (start + chunk_b).min(b);
            let sub = x.clone().slice([start..end, 0..l, 0..c]);
            chunks.push(self.forward_chunk(sub, end - start, l, c, h, dh, q_tile));
            start = end;
        }
        Tensor::cat(chunks, 0)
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
        q_tile: usize,
    ) -> Tensor<3> {
        let qkv = linear(x, self.qkv_w.clone(), Some(self.qkv_b.clone()))
            .reshape([b, l, 3, h, dh])
            .permute([2, 0, 3, 1, 4]); // [3, B, H, L, Dh]

        let mut parts = qkv.split(1, 0).into_iter();
        let q = parts.next().unwrap().squeeze_dim::<4>(0);
        let k = parts.next().unwrap().squeeze_dim::<4>(0);
        let v = parts.next().unwrap().squeeze_dim::<4>(0);

        let q = self.rope.rotate(self.q_norm.forward(q));
        let k = self.rope.rotate(self.k_norm.forward(k));

        let o = if q_tile >= l {
            attention(q, k, v, None, None, AttentionModuleOptions::default())
        } else {
            let mut q_outs = Vec::with_capacity(l.div_ceil(q_tile));
            let mut qs = 0;
            while qs < l {
                let qe = (qs + q_tile).min(l);
                let q_sub = q.clone().slice([0..b, 0..h, qs..qe, 0..dh]);
                let out_sub = attention(
                    q_sub,
                    k.clone(),
                    v.clone(),
                    None,
                    None,
                    AttentionModuleOptions::default(),
                );
                q_outs.push(out_sub);
                qs = qe;
            }
            Tensor::cat(q_outs, 2)
        };

        let o = o.swap_dims(1, 2).reshape([b, l, c]);
        linear(o, self.out_w.clone(), Some(self.out_b.clone()))
    }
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
