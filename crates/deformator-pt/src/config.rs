use serde::{Deserialize, Serialize};

pub const SLOT_NAMES: [&str; 12] = [
    "drums",
    "bass",
    "vocals",
    "piano",
    "ac_guitar",
    "e_guitar",
    "wind",
    "pitched_perc",
    "keys",
    "sitar",
    "sfx",
    "strings",
];

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BandSpec {
    pub ratio: f64,
    pub stride: usize,
    pub kernel: usize,
}

/// Architecture hyper-parameters matching `deformer.model.deformer.DeFormerConfig`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeFormerConfig {
    pub sources: Vec<String>,
    pub sample_rate: usize,
    pub audio_channels: usize,
    pub segment_samples: usize,
    pub dims: Vec<usize>,
    pub nfft: usize,
    pub hop_size: usize,
    pub band_ratios: Vec<f64>,
    pub band_strides: Vec<usize>,
    pub band_kernels: Vec<usize>,
    pub band_depths: Vec<usize>,
    pub band_compress: Vec<f64>,
    pub conv_kernel: usize,
    pub slot_width: usize,
    pub n_demix_layers: usize,
    pub mlp_ratio: f64,
}

impl Default for DeFormerConfig {
    fn default() -> Self {
        Self {
            sources: SLOT_NAMES.iter().map(|s| (*s).to_string()).collect(),
            sample_rate: 44100,
            audio_channels: 2,
            segment_samples: 176400,
            dims: vec![4, 256, 512],
            nfft: 4096,
            hop_size: 1024,
            band_ratios: vec![0.175, 0.392, 0.433],
            band_strides: vec![1, 4, 16],
            band_kernels: vec![3, 4, 16],
            band_depths: vec![3, 2, 1],
            band_compress: vec![4.0, 4.0, 4.0],
            conv_kernel: 3,
            slot_width: 512,
            n_demix_layers: 6,
            mlp_ratio: 4.0,
        }
    }
}

impl DeFormerConfig {
    pub fn bands(&self) -> Vec<BandSpec> {
        self.band_ratios
            .iter()
            .zip(self.band_strides.iter())
            .zip(self.band_kernels.iter())
            .map(|((&ratio, &stride), &kernel)| BandSpec {
                ratio,
                stride,
                kernel,
            })
            .collect()
    }

    /// Right-padding that makes the STFT frame count odd (exact match to Python `stft_padding`).
    pub fn stft_padding(&self) -> usize {
        let mut pad = self.hop_size - (self.segment_samples % self.hop_size);
        if ((self.segment_samples + pad) / self.hop_size) % 2 == 0 {
            pad += self.hop_size;
        }
        pad
    }

    /// `(Fr, T)` at the bottleneck.
    pub fn latent_shape(&self) -> (usize, usize) {
        let n_time = (self.segment_samples + self.stft_padding()) / self.hop_size + 1;
        let mut n_freq = self.nfft / 2 + 1;
        let bands = self.bands();
        for _ in 0..(self.dims.len() - 1) {
            let sizes = band_sizes(n_freq, &self.band_ratios);
            n_freq = sizes
                .iter()
                .zip(bands.iter())
                .map(|(&n, b)| downsampled_size(n, b.stride, b.kernel))
                .sum();
        }
        (n_freq, n_time)
    }
}

/// Bins per band for `n_freq` bins; band edges are rounded up (`low`, `low+mid`).
pub fn band_sizes(n_freq: usize, ratios: &[f64]) -> [usize; 3] {
    let low_end = ((n_freq as f64) * ratios[0]).ceil() as usize;
    let mid_end = ((n_freq as f64) * (ratios[0] + ratios[1])).ceil() as usize;
    [low_end, mid_end - low_end, n_freq - mid_end]
}

/// `(before, after)` frequency padding of one band before its strided convolution.
pub fn band_padding(n_bins: usize, stride: usize, kernel: usize) -> (usize, usize) {
    let total = if stride == 1 {
        kernel - 1
    } else {
        (stride - (n_bins % stride)) % stride
    };
    (total / 2, total - total / 2)
}

/// Bins left in a band after its padded strided convolution.
pub fn downsampled_size(n_bins: usize, stride: usize, kernel: usize) -> usize {
    let (before, after) = band_padding(n_bins, stride, kernel);
    (n_bins + before + after - kernel) / stride + 1
}

/// Head count whose head dim is a multiple of 4 and closest to `target_head_dim` (64).
pub fn pick_num_heads(dim: usize, target_head_dim: usize) -> usize {
    let mut best: Option<(usize, usize)> = None; // (dist, heads)
    for h in 1..=dim {
        if dim % h == 0 && (dim / h) % 4 == 0 {
            let head_dim = dim / h;
            let dist = head_dim.abs_diff(target_head_dim);
            match best {
                None => best = Some((dist, h)),
                Some((bd, bh)) => {
                    if dist < bd || (dist == bd && h > bh) {
                        best = Some((dist, h));
                    }
                }
            }
        }
    }
    best.expect("dim admits no head count with head_dim divisible by 4")
        .1
}
