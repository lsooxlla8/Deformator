use std::f64::consts::PI;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use deformator_audio::{AudioBuffer, resample, to_stereo};

use crate::EngineError;
use crate::model::{DeFormerModel, RenderStage};

#[derive(Debug, Clone)]
pub struct SeparationProgress {
    pub window_idx: usize,
    pub total_windows: usize,
    pub elapsed: Duration,
    pub eta: Option<Duration>,
    pub last_window_secs: f64,
    pub stage: RenderStage,
}

#[derive(Debug, Clone)]
pub struct SeparationResult {
    pub sample_rate: u32,
    /// `(stem_name, AudioBuffer)` in the order requested.
    pub stems: Vec<(String, AudioBuffer)>,
}

/// Whole-song overlap-add separator (`deformer/inference.py:Separator`).
pub struct Separator<'a> {
    model: &'a DeFormerModel,
    overlap: f32,
}

impl<'a> Separator<'a> {
    pub fn new(model: &'a DeFormerModel, overlap: f32) -> Result<Self, EngineError> {
        if !(0.0..1.0).contains(&overlap) {
            return Err(EngineError::InvalidInput(format!(
                "overlap must be in [0.0, 1.0), got {overlap}"
            )));
        }
        Ok(Self { model, overlap })
    }

    pub fn window_starts(&self, n_samples: usize) -> Vec<usize> {
        window_starts_for(self.model.config.segment_samples, n_samples, self.overlap)
    }

    /// Separate an arbitrary-length `AudioBuffer` into the requested `stems` (or all 12 if `None`).
    /// Output stems are resampled back to the input sample rate and trimmed to exact input length.
    pub fn separate<F>(
        &self,
        input: &AudioBuffer,
        stems: Option<&[String]>,
        cancel: Option<&AtomicBool>,
        mut on_progress: F,
    ) -> Result<SeparationResult, EngineError>
    where
        F: FnMut(SeparationProgress),
    {
        let input_sr = input.sample_rate;
        let input_len = input.num_frames();
        let model_sr = self.model.config.sample_rate as u32;

        // Resolve requested stem indices.
        let active_slots: Vec<usize> = match stems {
            Some(names) => {
                let mut idxs = Vec::with_capacity(names.len());
                for name in names {
                    let pos = self
                        .model
                        .config
                        .sources
                        .iter()
                        .position(|s| s == name)
                        .ok_or_else(|| EngineError::InvalidInput(format!("unknown stem '{name}'")))?;
                    idxs.push(pos);
                }
                idxs
            }
            None => (0..self.model.config.sources.len()).collect(),
        };

        // 1. Convert to stereo and resample to model rate (44100 Hz).
        let stereo = to_stereo(input);
        let working = if stereo.sample_rate != model_sr {
            resample(&stereo, model_sr)?
        } else {
            stereo
        };

        let n_model = working.num_frames();
        let seg = self.model.config.segment_samples;
        let padded_len = n_model.max(seg);
        let mut wav = working.channels;
        for ch in &mut wav {
            ch.resize(padded_len, 0.0);
        }

        let starts = self.window_starts(padded_len);
        let weight = floored_hann_window(seg);

        let n_active = active_slots.len();
        let n_ch = self.model.config.audio_channels;
        let mut acc: Vec<Vec<Vec<f32>>> = vec![vec![vec![0.0f32; padded_len]; n_ch]; n_active];
        let mut norm: Vec<f32> = vec![0.0f32; padded_len];

        let t0 = Instant::now();
        let total = starts.len();

        on_progress(SeparationProgress {
            window_idx: 0,
            total_windows: total,
            elapsed: Duration::ZERO,
            eta: None,
            last_window_secs: 0.0,
            stage: RenderStage::Idle,
        });

        let mut last_win_secs = 0.0f64;
        for (w_idx, &s) in starts.iter().enumerate() {
            if let Some(flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    return Err(EngineError::Cancelled);
                }
            }
            let w_t0 = Instant::now();
            let chunk: Vec<Vec<f32>> = wav.iter().map(|ch| ch[s..s + seg].to_vec()).collect();
            let out = self
                .model
                .forward_segment_with_telemetry(&chunk, &active_slots, cancel, |stage| {
                    let elapsed = t0.elapsed();
                    let eta = if w_idx > 0 {
                        let avg = elapsed.as_secs_f64() / w_idx as f64;
                        Some(Duration::from_secs_f64((total - w_idx) as f64 * avg))
                    } else {
                        None
                    };
                    on_progress(SeparationProgress {
                        window_idx: w_idx,
                        total_windows: total,
                        elapsed,
                        eta,
                        last_window_secs: last_win_secs,
                        stage,
                    });
                })?;

            for k in 0..n_active {
                for c in 0..n_ch {
                    let dst = &mut acc[k][c][s..s + seg];
                    let src = &out[k][c];
                    for i in 0..seg {
                        dst[i] += src[i] * weight[i];
                    }
                }
            }
            for i in 0..seg {
                norm[s + i] += weight[i];
            }

            last_win_secs = w_t0.elapsed().as_secs_f64();
            let elapsed = t0.elapsed();
            let done = w_idx + 1;
            let avg = elapsed.as_secs_f64() / done as f64;
            let remaining = (total - done) as f64 * avg;
            on_progress(SeparationProgress {
                window_idx: done,
                total_windows: total,
                elapsed,
                eta: Some(Duration::from_secs_f64(remaining)),
                last_window_secs: last_win_secs,
                stage: RenderStage::Idle,
            });
        }

        // Normalize by accumulated window weight and resample back to original input SR.
        let mut stem_results = Vec::with_capacity(n_active);
        for (k, &slot_idx) in active_slots.iter().enumerate() {
            let mut chs = Vec::with_capacity(n_ch);
            for c in 0..n_ch {
                let mut sig = Vec::with_capacity(n_model);
                for i in 0..n_model {
                    let w = norm[i].max(1e-8);
                    sig.push(acc[k][c][i] / w);
                }
                chs.push(sig);
            }
            let mut stem_buf = AudioBuffer {
                channels: chs,
                sample_rate: model_sr,
            };
            if input_sr != model_sr {
                stem_buf = resample(&stem_buf, input_sr)?;
                stem_buf.resize_frames(input_len);
            }
            stem_results.push((self.model.config.sources[slot_idx].clone(), stem_buf));
        }

        Ok(SeparationResult {
            sample_rate: input_sr,
            stems: stem_results,
        })
    }
}

/// Start offsets matching `deformer/inference.py:_window_starts`.
pub fn window_starts_for(seg: usize, n_samples: usize, overlap: f32) -> Vec<usize> {
    let hop = ((seg as f64) * (1.0 - overlap as f64)).round().max(1.0) as usize;
    let last_possible = n_samples.saturating_sub(seg);
    let mut starts: Vec<usize> = (0..=last_possible).step_by(hop).collect();
    if let Some(&last) = starts.last() {
        if last + seg < n_samples {
            starts.push(n_samples - seg);
        }
    } else {
        starts.push(0);
    }
    starts
}

/// `torch.hann_window(seg, periodic=True).clamp_min(1e-2)`.
pub fn floored_hann_window(seg: usize) -> Vec<f32> {
    (0..seg)
        .map(|i| {
            let w = 0.5 * (1.0 - (2.0 * PI * i as f64 / seg as f64).cos());
            (w as f32).max(1e-2)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_overlap_add_is_exact() {
        let seg = 1000usize;
        for &(n, overlap) in &[
            (999usize, 0.5f32),
            (1000, 0.0),
            (4321, 0.5),
            (4321, 0.75),
            (10000, 0.25),
        ] {
            let padded = n.max(seg);
            let input: Vec<f32> = (0..padded).map(|i| ((i as f32) * 0.037).sin()).collect();
            let starts = window_starts_for(seg, padded, overlap);
            let weight = floored_hann_window(seg);
            let mut acc = vec![0.0f32; padded];
            let mut norm = vec![0.0f32; padded];
            for s in starts {
                for i in 0..seg {
                    acc[s + i] += input[s + i] * weight[i];
                    norm[s + i] += weight[i];
                }
            }
            for i in 0..n {
                let got = acc[i] / norm[i].max(1e-8);
                assert!(
                    (got - input[i]).abs() < 1e-5,
                    "overlap-add mismatch at n={n}, overlap={overlap}, i={i}"
                );
            }
        }
    }
}
