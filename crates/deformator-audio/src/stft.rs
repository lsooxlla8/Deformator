use std::sync::Arc;

use rayon::prelude::*;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

/// Exact PyTorch-compatible STFT / iSTFT for DeFormer:
/// - `n_fft = 4096`, `hop_size = 1024`
/// - Rectangular window `ones(n_fft)`
/// - `normalized = true` (ortho scaling by `1 / sqrt(n_fft)`)
/// - `center = true`, `pad_mode = "reflect"`
pub struct DeFormerStft {
    pub nfft: usize,
    pub hop_size: usize,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    inv_sqrt_nfft: f32,
}

impl DeFormerStft {
    pub fn new(nfft: usize, hop_size: usize) -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(nfft);
        let c2r = planner.plan_fft_inverse(nfft);
        let inv_sqrt_nfft = 1.0 / (nfft as f32).sqrt();
        Self {
            nfft,
            hop_size,
            r2c,
            c2r,
            inv_sqrt_nfft,
        }
    }

    pub fn n_freq(&self) -> usize {
        self.nfft / 2 + 1
    }

    /// Compute a calibrated single-sided Hann-windowed magnitude spectrum for `samples`
    /// (zero-padded or truncated to `self.nfft`).
    ///
    /// Scaled so a 0 dBFS full-scale sinusoid yields magnitude `1.0` (`0.0 dBFS`),
    /// preventing flat clipping on loud mastered tracks and matching Parseval RMS via
    /// `rms_band = sqrt((1/3) * sum(mag[k]^2))`.
    pub fn hann_magnitude_spectrum(&self, samples: &[f32]) -> Vec<f32> {
        let n = self.nfft;
        let mut input = vec![0.0f32; n];
        let copy_len = samples.len().min(n);
        let denom = (n.saturating_sub(1)).max(1) as f32;
        for (i, dst) in input.iter_mut().take(copy_len).enumerate() {
            let w = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / denom).cos());
            *dst = samples[i] * w;
        }
        let mut spectrum = self.r2c.make_output_vec();
        let mut scratch = self.r2c.make_scratch_vec();
        self.r2c
            .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
            .expect("realfft forward failed");

        let n_freq = self.n_freq();
        let scale = 4.0 / n as f32;
        let mut mags = Vec::with_capacity(n_freq);
        for (k, c) in spectrum.iter().enumerate() {
            let s = if k == 0 || k + 1 == n_freq {
                scale * 0.5
            } else {
                scale
            };
            mags.push((c.re * c.re + c.im * c.im).sqrt() * s);
        }
        mags
    }

    /// Forward STFT on a single 1D signal `x` of length `L`.
    /// Returns `(re, im)` each in row-major `[F, T]` layout where `F = nfft/2 + 1`, `T = L / hop + 1`.
    pub fn stft_1d(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>, usize) {
        let pad = self.nfft / 2;
        let padded = reflect_pad_1d(x, pad);
        let n_frames = (padded.len() - self.nfft) / self.hop_size + 1;
        let n_freq = self.n_freq();

        let frames: Vec<Vec<Complex<f32>>> = (0..n_frames)
            .into_par_iter()
            .map(|t| {
                let start = t * self.hop_size;
                let mut input = padded[start..start + self.nfft].to_vec();
                let mut spectrum = self.r2c.make_output_vec();
                let mut scratch = self.r2c.make_scratch_vec();
                self.r2c
                    .process_with_scratch(&mut input, &mut spectrum, &mut scratch)
                    .expect("realfft forward failed");
                spectrum
            })
            .collect();

        let mut re = vec![0.0f32; n_freq * n_frames];
        let mut im = vec![0.0f32; n_freq * n_frames];
        let scale = self.inv_sqrt_nfft;
        for (t, spec) in frames.iter().enumerate() {
            for f in 0..n_freq {
                let idx = f * n_frames + t;
                re[idx] = spec[f].re * scale;
                im[idx] = spec[f].im * scale;
            }
        }
        (re, im, n_frames)
    }

    /// Forward STFT matching `DeFormer._stft`:
    /// `channels` is `[C][L_padded]` -> flat `[2*C, F, T]` where channels are `[ch0_re, ch0_im, ch1_re, ch1_im, ...]`.
    pub fn stft_multi(&self, channels: &[&[f32]]) -> (Vec<f32>, usize, usize) {
        let n_freq = self.n_freq();
        let results: Vec<(Vec<f32>, Vec<f32>, usize)> = channels
            .par_iter()
            .map(|ch| self.stft_1d(ch))
            .collect();
        let n_frames = results.first().map(|r| r.2).unwrap_or(0);
        let plane_len = n_freq * n_frames;
        let mut out = Vec::with_capacity(2 * channels.len() * plane_len);
        for (re, im, _) in results {
            out.extend_from_slice(&re);
            out.extend_from_slice(&im);
        }
        (out, n_freq, n_frames)
    }

    /// Inverse STFT on a single channel from `(re, im)` in `[F, T]` layout.
    /// Exact match to `torch.istft(..., window=ones(nfft), normalized=True, center=True)`.
    pub fn istft_1d(&self, re: &[f32], im: &[f32], n_frames: usize) -> Vec<f32> {
        let n_freq = self.n_freq();
        let pad = self.nfft / 2;
        let out_padded_len = self.nfft + (n_frames - 1) * self.hop_size;
        let scale = self.inv_sqrt_nfft;

        let time_frames: Vec<Vec<f32>> = (0..n_frames)
            .into_par_iter()
            .map(|t| {
                let mut spectrum = vec![Complex::new(0.0f32, 0.0f32); n_freq];
                for f in 0..n_freq {
                    let idx = f * n_frames + t;
                    spectrum[f] = Complex::new(re[idx], im[idx]);
                }
                // realfft requires purely real DC and Nyquist bins.
                spectrum[0].im = 0.0;
                spectrum[n_freq - 1].im = 0.0;

                let mut output = self.c2r.make_output_vec();
                let mut scratch = self.c2r.make_scratch_vec();
                self.c2r
                    .process_with_scratch(&mut spectrum, &mut output, &mut scratch)
                    .expect("realfft inverse failed");
                for v in &mut output {
                    *v *= scale;
                }
                output
            })
            .collect();

        let mut acc = vec![0.0f32; out_padded_len];
        let mut env = vec![0.0f32; out_padded_len];
        for (t, frame) in time_frames.iter().enumerate() {
            let start = t * self.hop_size;
            for i in 0..self.nfft {
                acc[start + i] += frame[i];
                env[start + i] += 1.0; // rectangular window^2 == 1.0
            }
        }

        // Remove `center = true` padding and divide by window-squared envelope.
        let trimmed_len = out_padded_len - 2 * pad;
        let mut out = Vec::with_capacity(trimmed_len);
        for i in pad..(out_padded_len - pad) {
            let w = env[i];
            out.push(if w > 1e-11 { acc[i] / w } else { 0.0 });
        }
        out
    }

    /// Inverse STFT for `[N, 2*C, F, T]` packed tensor -> `[N][C][L_trimmed]`.
    pub fn istft_batch(
        &self,
        spec: &[f32],
        n_items: usize,
        audio_channels: usize,
        n_frames: usize,
        target_len: usize,
    ) -> Vec<Vec<Vec<f32>>> {
        let n_freq = self.n_freq();
        let plane = n_freq * n_frames;
        let item_stride = 2 * audio_channels * plane;

        (0..n_items)
            .into_par_iter()
            .map(|item| {
                let base = item * item_stride;
                let mut chs = Vec::with_capacity(audio_channels);
                for c in 0..audio_channels {
                    let re_off = base + (2 * c) * plane;
                    let im_off = re_off + plane;
                    let mut wav = self.istft_1d(
                        &spec[re_off..re_off + plane],
                        &spec[im_off..im_off + plane],
                        n_frames,
                    );
                    wav.truncate(target_len);
                    chs.push(wav);
                }
                chs
            })
            .collect()
    }
}

/// Exact PyTorch `F.pad(x, (pad, pad), mode='reflect')` for 1D signals.
fn reflect_pad_1d(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    assert!(n > pad, "input length ({n}) must exceed reflect pad ({pad})");
    let mut out = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(x[i]);
    }
    out.extend_from_slice(x);
    for i in 1..=pad {
        out.push(x[n - 1 - i]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stft_istft_exact_reconstruction() {
        let stft = DeFormerStft::new(4096, 1024);
        let len = 176400 + 752; // exact DeFormer L_padded
        let sig: Vec<f32> = (0..len)
            .map(|i| {
                let t = i as f32 / 44100.0;
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 1234.5 * t).cos()
            })
            .collect();

        let (re, im, n_frames) = stft.stft_1d(&sig);
        assert_eq!(n_frames, 174);
        let recon = stft.istft_1d(&re, &im, n_frames);
        assert_eq!(recon.len(), len);

        let max_err = sig
            .iter()
            .zip(recon.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 1e-5, "STFT->iSTFT max_err too large: {max_err}");
    }
}
