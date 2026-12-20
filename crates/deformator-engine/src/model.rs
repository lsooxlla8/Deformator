use std::sync::atomic::{AtomicBool, Ordering};

use burn::tensor::{DType, Device, Tensor, TensorCreationOptions, TensorData};
use deformator_audio::DeFormerStft;
use deformator_pt::{DeFormerCheckpoint, DeFormerConfig};

use crate::blocks::{DeMixBottleneck, JointFusionLayer, PerSlotReadout};
use crate::sparse::{BandSplitDown, BandSplitUp};
use crate::weights::WeightLoader;
use crate::{EngineError, Precision};

/// Live neural execution telemetry emitted during each 4-second window pass.
#[derive(Debug, Clone)]
pub enum RenderStage {
    Idle,
    Stft {
        n_freq: usize,
        n_time: usize,
        rms: f32,
    },
    Encoder {
        level: usize,
        total_levels: usize,
        channels: usize,
        freq_bins: usize,
    },
    DeMix {
        layer: usize,
        total_layers: usize,
        fr: usize,
        t: usize,
        slot_width: usize,
    },
    DecodeSlot {
        slot_idx: usize,
        slot_name: String,
        done_slots: usize,
        total_slots: usize,
        stage: usize,
        total_stages: usize,
    },
    Istft {
        n_stems: usize,
    },
}

struct BurnDeFormer {
    encoder: Vec<BandSplitDown>,
    bottleneck: DeMixBottleneck,
    fusions: Vec<JointFusionLayer>,
    upsamplers: Vec<BandSplitUp>,
    readout: PerSlotReadout,
}

enum ModelBackend {
    Burn(Box<BurnDeFormer>),
    #[cfg(target_os = "macos")]
    Mps(Box<crate::mps::MpsDeFormer>),
}

pub struct DeFormerModel {
    pub config: DeFormerConfig,
    pub device: Device,
    pub precision: Precision,
    stft: DeFormerStft,
    backend: ModelBackend,
}

impl DeFormerModel {
    pub fn from_checkpoint(
        ckpt: &mut DeFormerCheckpoint,
        device: Device,
        precision: Precision,
    ) -> Result<Self, EngineError> {
        let cfg = ckpt.config.clone();

        // On macOS GPU, use native Apple MPSGraph (Metal Performance Shaders Graph)
        // unless the user explicitly requested CPU Flex (or `DEFORMATOR_USE_CUBECL=1`).
        #[cfg(target_os = "macos")]
        {
            let use_cpu = device == Device::flex();
            let force_cubecl = std::env::var_os("DEFORMATOR_USE_CUBECL").is_some();
            if !use_cpu && !force_cubecl {
                let mps = crate::mps::MpsDeFormer::from_checkpoint(ckpt, &cfg, precision)?;
                ckpt.clear_cache();
                return Ok(Self {
                    stft: DeFormerStft::new(cfg.nfft, cfg.hop_size),
                    config: cfg,
                    device,
                    precision,
                    backend: ModelBackend::Mps(Box::new(mps)),
                });
            }
        }

        let n_slots = cfg.sources.len();
        let (n_freq, n_time) = cfg.latent_shape();
        let bands = cfg.bands();
        let dims = &cfg.dims;
        let n_levels = dims.len() - 1;

        let mut loader = WeightLoader::new(ckpt, device.clone(), precision);

        let mut encoder = Vec::with_capacity(n_levels);
        for i in 0..n_levels {
            encoder.push(BandSplitDown::load(
                &mut loader,
                &format!("encoder.{i}"),
                dims[i + 1],
                &bands,
                &cfg.band_depths,
                &cfg.band_compress,
                cfg.conv_kernel,
            )?);
        }

        let bottleneck = DeMixBottleneck::load(
            &mut loader,
            "bottleneck",
            n_slots,
            cfg.slot_width,
            n_freq,
            n_time,
            cfg.n_demix_layers,
        )?;

        let mut fusions = Vec::with_capacity(n_levels);
        for (idx, level) in (1..dims.len()).rev().enumerate() {
            fusions.push(JointFusionLayer::load(
                &mut loader,
                &format!("fusions.{idx}"),
                dims[level],
                n_time,
            )?);
        }

        let mut upsamplers = Vec::with_capacity(n_levels.saturating_sub(1));
        for idx in 0..(n_levels.saturating_sub(1)) {
            upsamplers.push(BandSplitUp::load(
                &mut loader,
                &format!("upsamplers.{idx}"),
                &bands,
            )?);
        }

        let readout = PerSlotReadout::load(
            &mut loader,
            &format!("upsamplers.{}", n_levels - 1),
            &bands,
            n_slots,
        )?;

        ckpt.clear_cache();

        Ok(Self {
            stft: DeFormerStft::new(cfg.nfft, cfg.hop_size),
            config: cfg,
            device,
            precision,
            backend: ModelBackend::Burn(Box::new(BurnDeFormer {
                encoder,
                bottleneck,
                fusions,
                upsamplers,
                readout,
            })),
        })
    }

    /// Separate a single fixed-length stereo segment `[C][segment_samples]`.
    /// Returns `[active_slots.len()][C][segment_samples]` on CPU in f32.
    ///
    /// Because slots are completely independent after `DeMixBottleneck`, only `active_slots`
    /// are decoded through the Fusion + BandSplitUp + PerSlotReadout + iSTFT stages!
    pub fn forward_segment(
        &self,
        mix: &[Vec<f32>],
        active_slots: &[usize],
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<Vec<Vec<f32>>>, EngineError> {
        self.forward_segment_with_telemetry(mix, active_slots, cancel, |_| {})
    }

    pub fn forward_segment_with_telemetry<F>(
        &self,
        mix: &[Vec<f32>],
        active_slots: &[usize],
        cancel: Option<&AtomicBool>,
        mut on_stage: F,
    ) -> Result<Vec<Vec<Vec<f32>>>, EngineError>
    where
        F: FnMut(RenderStage),
    {
        let seg = self.config.segment_samples;
        let n_ch = self.config.audio_channels;
        if mix.len() != n_ch || mix[0].len() != seg {
            return Err(EngineError::InvalidInput(format!(
                "expected [{n_ch}, {seg}] segment, got [{}, {}]",
                mix.len(),
                mix.first().map_or(0, Vec::len)
            )));
        }

        // Compute window RMS for live telemetry.
        let mut sum_sq = 0.0f64;
        for ch in mix {
            for &s in ch {
                sum_sq += (s as f64) * (s as f64);
            }
        }
        let rms = (sum_sq / ((n_ch * seg).max(1) as f64)).sqrt() as f32;

        // 1. Pad and compute fp32 STFT on CPU via realfft.
        let pad = self.config.stft_padding();
        let padded_len = seg + pad;
        let padded_channels: Vec<Vec<f32>> = mix
            .iter()
            .map(|ch| {
                let mut v = Vec::with_capacity(padded_len);
                v.extend_from_slice(ch);
                v.resize(padded_len, 0.0);
                v
            })
            .collect();
        let refs: Vec<&[f32]> = padded_channels.iter().map(Vec::as_slice).collect();
        let (spec_flat, n_freq, n_time) = self.stft.stft_multi(&refs);
        on_stage(RenderStage::Stft {
            n_freq,
            n_time,
            rms,
        });

        let decoded_specs: Vec<f32> = match &self.backend {
            #[cfg(target_os = "macos")]
            ModelBackend::Mps(mps) => {
                mps.forward_spec(&spec_flat, n_freq, n_time, active_slots, cancel, &mut on_stage)?
            }
            ModelBackend::Burn(burn_net) => {
                let opts = TensorCreationOptions::new(self.device.clone())
                    .with_dtype(self.precision.to_dtype());
                let spec = Tensor::<4>::from_data(
                    TensorData::new(spec_flat, [1, 2 * n_ch, n_freq, n_time]),
                    opts,
                );

                // 2. Encoder (single mixture stream).
                let mut x = spec;
                let total_enc = burn_net.encoder.len();
                let mut levels: Vec<(Tensor<4>, Vec<usize>, Vec<usize>)> =
                    Vec::with_capacity(total_enc);
                for (idx, block) in burn_net.encoder.iter().enumerate() {
                    if is_cancelled(cancel) {
                        return Err(EngineError::Cancelled);
                    }
                    let (out, skip, sizes, sizes_in) = block.forward(x);
                    let [_, c_out, f_out, _] = out.dims();
                    on_stage(RenderStage::Encoder {
                        level: idx + 1,
                        total_levels: total_enc,
                        channels: c_out,
                        freq_bins: f_out,
                    });
                    levels.push((skip, sizes, sizes_in));
                    x = out;
                }

                // 3. De-Mix bottleneck (all K slots interact jointly).
                let [_, _, enc_fr, enc_t] = x.dims();
                let slot_width = self.config.slot_width;
                let slots = burn_net.bottleneck.forward(x, cancel, |layer, total_layers| {
                    on_stage(RenderStage::DeMix {
                        layer,
                        total_layers,
                        fr: enc_fr,
                        t: enc_t,
                        slot_width,
                    });
                })?; // [1, K, Fr, T, C]
                let [_, _, fr, t, c] = slots.dims();
                let slots_cfirst = slots.permute([0, 1, 4, 2, 3]); // [1, K, C, Fr, T]

                // 4. Shared decoder: batch 4 active stems at a time through shared JointFusion +
                //    BandSplitUp stages (4x fewer GPU dispatches & weight reads while keeping VRAM < 400 MB),
                //    then run per-slot readout for each stem in the batch!
                let mut decoded_specs: Vec<f32> =
                    Vec::with_capacity(active_slots.len() * 2 * n_ch * n_freq * n_time);
                let n_levels = levels.len();
                let total_slots = active_slots.len();
                const DECODE_BATCH: usize = 4;

                let mut batch_start = 0;
                while batch_start < total_slots {
                    if is_cancelled(cancel) {
                        return Err(EngineError::Cancelled);
                    }
                    let batch_end = (batch_start + DECODE_BATCH).min(total_slots);
                    let batch_slots = &active_slots[batch_start..batch_end];
                    let bs = batch_slots.len();

                    // Gather `[bs, C, Fr, T]` for this batch of active slots.
                    let mut slot_tensors = Vec::with_capacity(bs);
                    for &slot_idx in batch_slots {
                        slot_tensors.push(
                            slots_cfirst
                                .clone()
                                .slice([0..1, slot_idx..slot_idx + 1, 0..c, 0..fr, 0..t])
                                .squeeze_dim::<4>(1),
                        );
                    }
                    let mut h = if bs == 1 {
                        slot_tensors.pop().unwrap()
                    } else {
                        Tensor::cat(slot_tensors, 0)
                    };

                    let lead_slot = batch_slots[0];
                    let lead_name = self.config.sources[lead_slot].clone();
                    for stage in 0..n_levels {
                        if is_cancelled(cancel) {
                            return Err(EngineError::Cancelled);
                        }
                        on_stage(RenderStage::DecodeSlot {
                            slot_idx: lead_slot,
                            slot_name: lead_name.clone(),
                            done_slots: batch_start,
                            total_slots,
                            stage: stage + 1,
                            total_stages: n_levels,
                        });
                        let (skip, sizes, sizes_in) = &levels[n_levels - 1 - stage];
                        let skip_batched = if bs == 1 {
                            skip.clone()
                        } else {
                            skip.clone().repeat_dim(0, bs)
                        };
                        h = burn_net.fusions[stage].forward(h, skip_batched);
                        if stage < burn_net.upsamplers.len() {
                            h = burn_net.upsamplers[stage].forward(h, sizes, sizes_in);
                        } else {
                            let [_, hc, hfr, ht] = h.dims();
                            for (bi, &slot_idx) in batch_slots.iter().enumerate() {
                                if is_cancelled(cancel) {
                                    return Err(EngineError::Cancelled);
                                }
                                let hi = if bs == 1 {
                                    h.clone()
                                } else {
                                    h.clone().slice([bi..bi + 1, 0..hc, 0..hfr, 0..ht])
                                };
                                let out_i =
                                    burn_net.readout.forward_slot(slot_idx, hi, sizes, sizes_in);
                                let spec_f32: Vec<f32> = out_i
                                    .cast(DType::F32)
                                    .into_data()
                                    .try_to_vec::<f32>()
                                    .map_err(|e| {
                                        EngineError::Runtime(format!(
                                            "tensor readback failed: {e:?}"
                                        ))
                                    })?;
                                decoded_specs.extend_from_slice(&spec_f32);
                            }
                        }
                    }
                    batch_start = batch_end;
                }
                decoded_specs
            }
        };

        // 5. Inverse STFT in fp32 on CPU (parallel across stems via rayon).
        on_stage(RenderStage::Istft {
            n_stems: active_slots.len(),
        });
        let stems = self
            .stft
            .istft_batch(&decoded_specs, active_slots.len(), n_ch, n_time, seg);
        Ok(stems)
    }
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|f| f.load(Ordering::Relaxed))
}
