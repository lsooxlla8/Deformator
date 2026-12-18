use burn::tensor::activation::{gelu, glu, silu};
use burn::tensor::module::{conv1d, conv2d, conv_transpose2d};
use burn::tensor::ops::{ConvOptions, ConvTransposeOptions};
use burn::tensor::{DType, Tensor};
use deformator_pt::{BandSpec, band_padding, band_sizes};

use crate::EngineError;
use crate::weights::WeightLoader;

/// `nn.GroupNorm(1, C)` over `[N, C, T]` computed in fp32 for stability.
pub struct GroupNorm1 {
    weight: Tensor<3>, // [1, C, 1]
    bias: Tensor<3>,   // [1, C, 1]
    eps: f64,
}

impl GroupNorm1 {
    pub fn load(loader: &mut WeightLoader<'_>, prefix: &str) -> Result<Self, EngineError> {
        let w = loader.load_1d(&format!("{prefix}.weight"))?;
        let b = loader.load_1d(&format!("{prefix}.bias"))?;
        let c = w.dims()[0];
        Ok(Self {
            weight: w.reshape([1, c, 1]),
            bias: b.reshape([1, c, 1]),
            eps: 1e-5,
        })
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let orig_dtype = x.dtype();
        let [n, c, t] = x.dims();
        let xf = x.cast(DType::F32);
        let flat = xf.reshape([n, c * t]);
        let mean = flat.clone().mean_dim(1); // [N, 1]
        let centered = flat - mean;
        let var = centered.clone().powi_scalar(2).mean_dim(1); // [N, 1]
        let norm = centered / (var + self.eps).sqrt();
        let norm = norm.reshape([n, c, t]).cast(orig_dtype);
        norm * self.weight.clone() + self.bias.clone()
    }
}

/// Residual gated-conv layer over time (`deformer/model/sparse.py:GatedConvLayer`).
pub struct GatedConvLayer {
    norm_in: GroupNorm1,
    expand_w: Tensor<3>,
    expand_b: Tensor<1>,
    depthwise_w: Tensor<3>,
    depthwise_b: Tensor<1>,
    norm_hidden: GroupNorm1,
    project_w: Tensor<3>,
    project_b: Tensor<1>,
    kernel: usize,
    hidden: usize,
}

impl GatedConvLayer {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        kernel: usize,
        hidden: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            norm_in: GroupNorm1::load(loader, &format!("{prefix}.norm_in"))?,
            expand_w: loader.load_3d(&format!("{prefix}.expand.weight"))?,
            expand_b: loader.load_1d(&format!("{prefix}.expand.bias"))?,
            depthwise_w: loader.load_3d(&format!("{prefix}.depthwise.weight"))?,
            depthwise_b: loader.load_1d(&format!("{prefix}.depthwise.bias"))?,
            norm_hidden: GroupNorm1::load(loader, &format!("{prefix}.norm_hidden"))?,
            project_w: loader.load_3d(&format!("{prefix}.project.weight"))?,
            project_b: loader.load_1d(&format!("{prefix}.project.bias"))?,
            kernel,
            hidden,
        })
    }

    pub fn forward(&self, x: Tensor<3>) -> Tensor<3> {
        let pad = self.kernel / 2;
        let h = self.norm_in.forward(x);
        let h = conv1d(
            h,
            self.expand_w.clone(),
            Some(self.expand_b.clone()),
            ConvOptions::new([1], [pad], [1], 1),
        );
        let h = glu(h, 1);
        let h = conv1d(
            h,
            self.depthwise_w.clone(),
            Some(self.depthwise_b.clone()),
            ConvOptions::new([1], [pad], [1], self.hidden),
        );
        let h = self.norm_hidden.forward(h);
        let h = silu(h);
        conv1d(
            h,
            self.project_w.clone(),
            Some(self.project_b.clone()),
            ConvOptions::new([1], [0], [1], 1),
        )
    }
}

pub struct GatedConvStack {
    layers: Vec<GatedConvLayer>,
}

impl GatedConvStack {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        channels: usize,
        depth: usize,
        compress: f64,
        kernel: usize,
    ) -> Result<Self, EngineError> {
        let hidden = (channels as f64 / compress) as usize;
        let mut layers = Vec::with_capacity(depth);
        for i in 0..depth {
            layers.push(GatedConvLayer::load(
                loader,
                &format!("{prefix}.layers.{i}"),
                kernel,
                hidden,
            )?);
        }
        Ok(Self { layers })
    }

    pub fn forward(&self, mut x: Tensor<3>) -> Tensor<3> {
        for layer in &self.layers {
            x = x.clone() + layer.forward(x);
        }
        x
    }
}

pub struct BandSplitDown {
    bands: Vec<BandSpec>,
    band_convs_w: Vec<Tensor<4>>,
    band_convs_b: Vec<Tensor<1>>,
    band_mixers: Vec<GatedConvStack>,
    merge_w: Tensor<4>,
    merge_b: Tensor<1>,
    merge_pad: usize,
}

impl BandSplitDown {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        channels_out: usize,
        bands: &[BandSpec],
        depths: &[usize],
        compress: &[f64],
        conv_kernel: usize,
    ) -> Result<Self, EngineError> {
        let mut band_convs_w = Vec::with_capacity(bands.len());
        let mut band_convs_b = Vec::with_capacity(bands.len());
        let mut band_mixers = Vec::with_capacity(bands.len());

        for i in 0..bands.len() {
            band_convs_w.push(loader.load_4d(&format!("{prefix}.band_convs.{i}.weight"))?);
            band_convs_b.push(loader.load_1d(&format!("{prefix}.band_convs.{i}.bias"))?);
            band_mixers.push(GatedConvStack::load(
                loader,
                &format!("{prefix}.band_mixers.{i}"),
                channels_out,
                depths[i],
                compress[i],
                conv_kernel,
            )?);
        }

        let merge_w = loader.load_4d(&format!("{prefix}.merge.weight"))?;
        let merge_b = loader.load_1d(&format!("{prefix}.merge.bias"))?;
        let merge_kernel = merge_w.dims()[2];

        Ok(Self {
            bands: bands.to_vec(),
            band_convs_w,
            band_convs_b,
            band_mixers,
            merge_w,
            merge_b,
            merge_pad: (merge_kernel - 1) / 2,
        })
    }

    fn mix_over_time(mixer: &GatedConvStack, band: Tensor<4>) -> Tensor<4> {
        let [b, c, f, t] = band.dims();
        let rows = band.swap_dims(1, 2).reshape([b * f, c, t]);
        let rows = mixer.forward(rows);
        let out = rows.reshape([b, f, c, t]).swap_dims(1, 2);
        gelu(out)
    }

    /// `x [B, Cin, F, T] -> (out [B, Cout, F', T], skip [B, Cout, F', T], sizes_after, sizes_before)`
    pub fn forward(&self, x: Tensor<4>) -> (Tensor<4>, Tensor<4>, Vec<usize>, Vec<usize>) {
        let n_freq = x.dims()[2];
        let ratios: Vec<f64> = self.bands.iter().map(|b| b.ratio).collect();
        let sizes_in = band_sizes(n_freq, &ratios).to_vec();
        let parts = x.split_with_sizes(sizes_in.clone(), 2);

        let mut outs = Vec::with_capacity(self.bands.len());
        let mut sizes_after = Vec::with_capacity(self.bands.len());

        for (i, band) in parts.into_iter().enumerate() {
            let spec = self.bands[i];
            let (before, after) = band_padding(band.dims()[2], spec.stride, spec.kernel);
            let conv_out = conv2d(
                band,
                self.band_convs_w[i].clone(),
                Some(self.band_convs_b[i].clone()),
                ConvOptions {
                    stride: [spec.stride, 1],
                    padding: [(before, after), (0, 0)],
                    dilation: [1, 1],
                    groups: 1,
                },
            );
            let mixed = Self::mix_over_time(&self.band_mixers[i], conv_out);
            sizes_after.push(mixed.dims()[2]);
            outs.push(mixed);
        }

        let skip = Tensor::cat(outs, 2);
        let p = self.merge_pad;
        let out = conv2d(
            skip.clone(),
            self.merge_w.clone(),
            Some(self.merge_b.clone()),
            ConvOptions::new([1, 1], [p, p], [1, 1], 1),
        );
        (out, skip, sizes_after, sizes_in)
    }
}

pub struct BandSplitUp {
    bands: Vec<BandSpec>,
    band_convs_w: Vec<Tensor<4>>,
    band_convs_b: Vec<Tensor<1>>,
}

impl BandSplitUp {
    pub fn load(
        loader: &mut WeightLoader<'_>,
        prefix: &str,
        bands: &[BandSpec],
    ) -> Result<Self, EngineError> {
        let mut band_convs_w = Vec::with_capacity(bands.len());
        let mut band_convs_b = Vec::with_capacity(bands.len());
        for i in 0..bands.len() {
            band_convs_w.push(loader.load_4d(&format!("{prefix}.band_convs.{i}.weight"))?);
            band_convs_b.push(loader.load_1d(&format!("{prefix}.band_convs.{i}.bias"))?);
        }
        Ok(Self {
            bands: bands.to_vec(),
            band_convs_w,
            band_convs_b,
        })
    }

    pub fn forward(&self, x: Tensor<4>, sizes: &[usize], sizes_out: &[usize]) -> Tensor<4> {
        let parts = x.split_with_sizes(sizes.to_vec(), 2);
        let mut outs = Vec::with_capacity(self.bands.len());
        for (i, band) in parts.into_iter().enumerate() {
            let spec = self.bands[i];
            let target = sizes_out[i];
            let up = conv_transpose2d(
                band,
                self.band_convs_w[i].clone(),
                Some(self.band_convs_b[i].clone()),
                ConvTransposeOptions::new([spec.stride, 1], [0, 0], [0, 0], [1, 1], 1),
            );
            let [b, c, up_f, t] = up.dims();
            let start = target.abs_diff(up_f) / 2;
            let trimmed = up.slice([0..b, 0..c, start..(start + target), 0..t]);
            outs.push(trimmed);
        }
        Tensor::cat(outs, 2)
    }
}
