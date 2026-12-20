use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use deformator_audio::{AudioBuffer, DeFormerStft, OutputFormat, decode_media, write_audio};
use deformator_engine::{
    DeFormerModel, DevicePreference, DownloadProgress, OFFICIAL_MODELS, Precision, RenderStage,
    SeparationProgress, SeparationResult, Separator, default_models_dir, default_output_dir,
    download_model, find_model, is_model_installed, model_path, resolve_device,
};
use deformator_pt::{DeFormerCheckpoint, SLOT_NAMES};
use eframe::egui::{self, Color32, RichText, Stroke, pos2, vec2};

use crate::audio_player::{PlaybackSource, StemPlayer};
use crate::settings::AppSettings;
use crate::theme::{FuiColors, apply_fui_theme, font_bold, font_regular};
use crate::widgets::{
    FuiIcon, LiveFrameAnalysis, PipelineTelemetry, ScopeInteraction, WaveformData, format_time,
    fui_button, fui_icon_button, fui_panel_sized, paint_detailed_waveform,
    paint_mini_stem_waveform, paint_neural_pipeline, paint_segmented_meter, truncate_label,
};

#[derive(Clone, PartialEq, Eq)]
struct ModelCacheKey {
    ckpt_path: PathBuf,
    device_pref: DevicePreference,
    precision: Precision,
}

type CachedModel = Arc<Mutex<Option<(ModelCacheKey, DeFormerModel)>>>;

enum WorkerMsg {
    Log(String),
    MediaLoaded {
        path: PathBuf,
        buffer: AudioBuffer,
        wave: WaveformData,
    },
    MediaFailed(String),
    DownloadProgress {
        model_id: String,
        progress: DownloadProgress,
    },
    DownloadDone {
        model_id: String,
        path: PathBuf,
    },
    DownloadFailed {
        model_id: String,
        error: String,
    },
    SeparationProgress(SeparationProgress),
    SeparationDone {
        result: SeparationResult,
        stem_waves: Vec<Vec<f32>>,
        stem_rms: [f32; 12],
        output_dir: PathBuf,
        elapsed: Duration,
    },
    SeparationFailed(String),
}

pub struct DeformatorApp {
    start_instant: Instant,

    // Input media & real-time DSP analysis
    input_path: Option<PathBuf>,
    input_audio: Option<AudioBuffer>,
    input_wave: WaveformData,
    fft_analyzer: DeFormerStft,
    live_analysis: LiveFrameAnalysis,
    last_analysis_bucket: Option<usize>,
    trim_start: f32,
    trim_end: f32,
    is_decoding: bool,

    // Configuration
    selected_model_id: String,
    custom_ckpt_path: Option<PathBuf>,
    models_dir: PathBuf,
    hf_token: String,
    device_pref: DevicePreference,
    precision: Precision,
    overlap: f32,
    output_format: OutputFormat,
    /// `None` means save next to the input file as `<filename>_stems/`.
    custom_output_dir: Option<PathBuf>,
    stem_enabled: [bool; 12],

    // Cached neural model (avoids reloading 184-623 MB weights across runs!)
    cached_model: CachedModel,

    // Separation runtime
    is_separating: bool,
    sep_progress: Option<SeparationProgress>,
    sep_cancel: Option<Arc<AtomicBool>>,
    last_output_dir: Option<PathBuf>,

    // Download runtime
    downloading_model: Option<String>,
    download_progress: Option<DownloadProgress>,
    download_cancel: Option<Arc<AtomicBool>>,

    // Unified real-time audio engine (both pre-separation source & 12-stem mixer!)
    player: StemPlayer,
    stem_waves: Vec<Vec<f32>>,
    stem_rms: [f32; 12],
    stem_slot_map: Vec<usize>, // maps mixer index -> slot index 0..12
    has_stems: bool,

    // Persistent settings & GUI renderer diagnostics
    settings: AppSettings,
    show_settings: bool,
    gui_adapter_label: Arc<Mutex<String>>,
    settings_restart_needed: bool,

    // Worker comms & log
    tx: Sender<WorkerMsg>,
    rx: Receiver<WorkerMsg>,
    logs: Vec<String>,
    status_line: String,
}

impl DeformatorApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        initial_file: Option<PathBuf>,
        settings: AppSettings,
        gui_adapter_label: Arc<Mutex<String>>,
    ) -> Self {
        apply_fui_theme(&cc.egui_ctx);
        let (tx, rx) = mpsc::channel();
        let models_dir = default_models_dir();
        let (_, dev_name) = resolve_device(DevicePreference::Auto);

        let mut app = Self {
            start_instant: Instant::now(),
            input_path: None,
            input_audio: None,
            input_wave: WaveformData::default(),
            fft_analyzer: DeFormerStft::new(4096, 1024),
            live_analysis: LiveFrameAnalysis::default(),
            last_analysis_bucket: None,
            trim_start: 0.0,
            trim_end: 1.0,
            is_decoding: false,
            selected_model_id: "deformer_s".into(),
            custom_ckpt_path: None,
            models_dir,
            hf_token: std::env::var("HF_TOKEN").unwrap_or_default(),
            device_pref: DevicePreference::Auto,
            precision: Precision::F16,
            overlap: 0.25,
            output_format: OutputFormat::WavF32,
            custom_output_dir: None,
            stem_enabled: [true; 12],
            cached_model: Arc::new(Mutex::new(None)),
            is_separating: false,
            sep_progress: None,
            sep_cancel: None,
            last_output_dir: None,
            downloading_model: None,
            download_progress: None,
            download_cancel: None,
            player: StemPlayer::new(),
            stem_waves: Vec::new(),
            stem_rms: [0.0; 12],
            stem_slot_map: Vec::new(),
            has_stems: false,
            settings,
            show_settings: false,
            gui_adapter_label,
            settings_restart_needed: false,
            tx,
            rx,
            logs: Vec::new(),
            status_line: format!("READY · {dev_name}"),
        };
        app.push_log(format!("ONLINE · BACKEND: {dev_name}"));
        app.push_log("OUTPUT: <INPUT_DIR>/<FILENAME>_stems");
        if let Some(path) = initial_file {
            if path.is_file() {
                app.load_media_file(path);
            }
        }
        app
    }

    fn push_log(&mut self, msg: impl Into<String>) {
        let secs = self.start_instant.elapsed().as_secs_f64();
        self.logs.push(format!("[{:07.2}s] {}", secs, msg.into()));
        if self.logs.len() > 300 {
            self.logs.drain(0..100);
        }
    }

    fn poll_worker(&mut self) {
        while let Ok(msg) = self.rx.try_recv() {
            match msg {
                WorkerMsg::Log(s) => self.push_log(s),
                WorkerMsg::MediaLoaded { path, buffer, wave } => {
                    let fname = path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("MEDIA")
                        .to_string();
                    let info = format!(
                        "{} · {}CH · {}HZ · {}",
                        fname,
                        buffer.num_channels(),
                        buffer.sample_rate,
                        format_time(buffer.duration_secs())
                    );
                    self.player.load_input(&buffer);
                    self.input_path = Some(path);
                    self.input_audio = Some(buffer);
                    self.input_wave = wave;
                    self.last_analysis_bucket = None;
                    self.live_analysis = LiveFrameAnalysis::default();
                    self.trim_start = 0.0;
                    self.trim_end = 1.0;
                    self.has_stems = false;
                    self.stem_waves.clear();
                    self.stem_rms = [0.0; 12];
                    self.stem_slot_map.clear();
                    self.is_decoding = false;
                    self.status_line = info.clone();
                    self.push_log(format!("LOADED {info}"));
                    self.update_live_analysis();
                }
                WorkerMsg::MediaFailed(e) => {
                    self.is_decoding = false;
                    self.status_line = format!("DECODE ERROR: {e}");
                    self.push_log(format!("ERROR: {e}"));
                }
                WorkerMsg::DownloadProgress { model_id, progress } => {
                    self.downloading_model = Some(model_id);
                    self.download_progress = Some(progress);
                }
                WorkerMsg::DownloadDone { model_id, path } => {
                    self.downloading_model = None;
                    self.download_progress = None;
                    self.download_cancel = None;
                    self.selected_model_id = model_id.clone();
                    self.custom_ckpt_path = None;
                    self.status_line = format!("MODEL READY · {}", model_id.to_uppercase());
                    self.push_log(format!("VERIFIED SHA-256: {}", path.display()));
                }
                WorkerMsg::DownloadFailed { model_id, error } => {
                    self.downloading_model = None;
                    self.download_progress = None;
                    self.download_cancel = None;
                    self.status_line = format!("DOWNLOAD FAILED ({model_id}): {error}");
                    self.push_log(format!("ERROR [{model_id}]: {error}"));
                }
                WorkerMsg::SeparationProgress(p) => {
                    let eta_s = p
                        .eta
                        .map(|d| format!("ETA {:.0}S", d.as_secs_f64()))
                        .unwrap_or_else(|| "JIT/TUNING".into());
                    let stage_txt = match &p.stage {
                        RenderStage::Idle => "OLA".into(),
                        RenderStage::Stft { .. } => "STFT".into(),
                        RenderStage::Encoder { level, total_levels, .. } => {
                            format!("ENC {level}/{total_levels}")
                        }
                        RenderStage::DeMix { layer, total_layers, .. } => {
                            format!("DEMIX {layer}/{total_layers}")
                        }
                        RenderStage::DecodeSlot { slot_name, .. } => {
                            format!("DEC {}", slot_name.to_uppercase())
                        }
                        RenderStage::Istft { .. } => "ISTFT".into(),
                    };
                    self.status_line = format!(
                        "WIN {}/{} · {stage_txt} · {:.1}S/WIN · {eta_s}",
                        p.window_idx.min(p.total_windows),
                        p.total_windows,
                        p.last_window_secs
                    );
                    self.sep_progress = Some(p);
                }
                WorkerMsg::SeparationDone {
                    result,
                    stem_waves,
                    stem_rms,
                    output_dir,
                    elapsed,
                } => {
                    let slot_map: Vec<usize> = result
                        .stems
                        .iter()
                        .filter_map(|(name, _)| SLOT_NAMES.iter().position(|&s| s == name))
                        .collect();
                    let count = result.stems.len();
                    self.player.load_stems(result.stems);
                    self.stem_waves = stem_waves;
                    self.stem_rms = stem_rms;
                    self.stem_slot_map = slot_map;
                    self.has_stems = count > 0;
                    self.is_separating = false;
                    self.sep_cancel = None;
                    self.last_output_dir = Some(output_dir.clone());
                    self.status_line = format!(
                        "DONE · {count} STEMS IN {:.1}S -> {}",
                        elapsed.as_secs_f64(),
                        output_dir.display()
                    );
                    self.push_log(self.status_line.clone());
                }
                WorkerMsg::SeparationFailed(e) => {
                    self.is_separating = false;
                    self.sep_cancel = None;
                    self.status_line = format!("HALTED: {e}");
                    self.push_log(format!("SEPARATION ERROR: {e}"));
                }
            }
        }
    }

    fn load_media_file(&mut self, path: PathBuf) {
        self.is_decoding = true;
        self.status_line = format!(
            "DECODING {}...",
            path.file_name().and_then(|s| s.to_str()).unwrap_or("FILE")
        );
        let tx = self.tx.clone();
        thread::spawn(move || match decode_media(&path) {
            Ok(buffer) => {
                let wave = compute_waveform(&buffer, 2400);
                let _ = tx.send(WorkerMsg::MediaLoaded { path, buffer, wave });
            }
            Err(e) => {
                let _ = tx.send(WorkerMsg::MediaFailed(e.to_string()));
            }
        });
    }

    fn start_download(&mut self, model_id: &str) {
        if self.downloading_model.is_some() {
            return;
        }
        let Some(spec) = find_model(model_id) else {
            return;
        };
        let dir = self.models_dir.clone();
        let token = if self.hf_token.trim().is_empty() {
            None
        } else {
            Some(self.hf_token.clone())
        };
        let cancel = Arc::new(AtomicBool::new(false));
        self.download_cancel = Some(Arc::clone(&cancel));
        self.downloading_model = Some(spec.id.to_string());
        self.download_progress = Some(DownloadProgress {
            downloaded_bytes: 0,
            total_bytes: spec.approx_size_bytes,
        });
        self.push_log(format!("DOWNLOADING {} FROM HUGGINGFACE...", spec.filename));

        let tx = self.tx.clone();
        thread::spawn(move || {
            let res = download_model(spec, &dir, token.as_deref(), Some(&cancel), |p| {
                let _ = tx.send(WorkerMsg::DownloadProgress {
                    model_id: spec.id.to_string(),
                    progress: p,
                });
            });
            match res {
                Ok(path) => {
                    let _ = tx.send(WorkerMsg::DownloadDone {
                        model_id: spec.id.to_string(),
                        path,
                    });
                }
                Err(e) => {
                    let _ = tx.send(WorkerMsg::DownloadFailed {
                        model_id: spec.id.to_string(),
                        error: e.to_string(),
                    });
                }
            }
        });
    }

    fn active_checkpoint_path(&self) -> Option<PathBuf> {
        if let Some(ref custom) = self.custom_ckpt_path {
            if custom.is_file() {
                return Some(custom.clone());
            }
        }
        let spec = find_model(&self.selected_model_id)?;
        if is_model_installed(&self.models_dir, spec) {
            Some(model_path(&self.models_dir, spec))
        } else {
            None
        }
    }

    /// Resolve the destination directory `<parent>/<filename>_stems` (next to input file by default).
    fn resolved_output_folder(&self) -> PathBuf {
        let stem_name = self
            .input_path
            .as_ref()
            .and_then(|p| p.file_stem())
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let folder_name = format!("{stem_name}_stems");
        let base_dir = if let Some(ref custom) = self.custom_output_dir {
            custom.clone()
        } else if let Some(parent) = self
            .input_path
            .as_ref()
            .and_then(|p| p.parent())
            .filter(|p| !p.as_os_str().is_empty() && p.as_os_str() != "/")
        {
            parent.to_path_buf()
        } else {
            default_output_dir()
        };
        base_dir.join(folder_name)
    }

    fn start_separation(&mut self) {
        if self.is_separating {
            return;
        }
        let Some(audio) = self.input_audio.clone() else {
            self.status_line = "LOAD AN AUDIO OR VIDEO FILE FIRST".into();
            return;
        };
        let Some(ckpt_path) = self.active_checkpoint_path() else {
            self.status_line = "DOWNLOAD OR SELECT A MODEL FIRST".into();
            return;
        };

        let active_stems: Vec<String> = SLOT_NAMES
            .iter()
            .enumerate()
            .filter(|(i, _)| self.stem_enabled[*i])
            .map(|(_, s)| (*s).to_string())
            .collect();
        if active_stems.is_empty() {
            self.status_line = "ENABLE AT LEAST ONE STEM".into();
            return;
        }

        let mut out_folder = self.resolved_output_folder();
        if let Err(e) = fs::create_dir_all(&out_folder) {
            let fallback = default_output_dir().join(
                out_folder
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("output_stems"),
            );
            self.push_log(format!(
                "OUTPUT FALLBACK ({e}) -> {}",
                fallback.display()
            ));
            out_folder = fallback;
        }

        let total_frames = audio.num_frames();
        let s_frame = ((self.trim_start as f64) * total_frames as f64).round() as usize;
        let e_frame = ((self.trim_end as f64) * total_frames as f64).round() as usize;
        let sliced = audio.slice_frames(s_frame, e_frame);

        let device_pref = self.device_pref;
        let precision = self.precision;
        let overlap = self.overlap;
        let out_fmt = self.output_format;
        let cancel = Arc::new(AtomicBool::new(false));
        self.sep_cancel = Some(Arc::clone(&cancel));
        self.is_separating = true;
        self.sep_progress = None;
        self.status_line = "PREPARING MODEL...".into();

        let cache = Arc::clone(&self.cached_model);
        let tx = self.tx.clone();
        thread::spawn(move || {
            let t0 = Instant::now();
            let cache_key = ModelCacheKey {
                ckpt_path: ckpt_path.clone(),
                device_pref,
                precision,
            };

            let run = (|| -> Result<SeparationResult, String> {
                let mut cache_guard = cache.lock().map_err(|_| "model lock poisoned".to_string())?;
                let needs_load = match cache_guard.as_ref() {
                    Some((k, _)) => *k != cache_key,
                    None => true,
                };
                if needs_load {
                    // Drop old model FIRST so peak VRAM never holds two models simultaneously!
                    *cache_guard = None;
                    let (device, dev_name) = resolve_device(device_pref);
                    let _ = tx.send(WorkerMsg::Log(format!(
                        "LOADING {} ON {} ({})",
                        ckpt_path
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("MODEL"),
                        dev_name,
                        precision.label()
                    )));
                    let mut ckpt =
                        DeFormerCheckpoint::open(&ckpt_path).map_err(|e| e.to_string())?;
                    let model = DeFormerModel::from_checkpoint(&mut ckpt, device, precision)
                        .map_err(|e| e.to_string())?;
                    let _ = tx.send(WorkerMsg::Log(format!(
                        "WEIGHTS READY IN {:.2}S (CACHED IN VRAM)",
                        t0.elapsed().as_secs_f64()
                    )));
                    *cache_guard = Some((cache_key, model));
                } else {
                    let _ = tx.send(WorkerMsg::Log("REUSING CACHED MODEL IN MEMORY".into()));
                }

                let (_, model) = cache_guard.as_ref().unwrap();
                let sep = Separator::new(model, overlap).map_err(|e| e.to_string())?;
                let result = sep
                    .separate(&sliced, Some(&active_stems), Some(&cancel), |p| {
                        let _ = tx.send(WorkerMsg::SeparationProgress(p));
                    })
                    .map_err(|e| e.to_string())?;

                fs::create_dir_all(&out_folder).map_err(|e| e.to_string())?;
                for (name, buf) in &result.stems {
                    let p = out_folder.join(format!("{name}.{}", out_fmt.extension()));
                    write_audio(&p, buf, out_fmt).map_err(|e| e.to_string())?;
                }
                Ok(result)
            })();

            match run {
                Ok(result) => {
                    let stem_waves: Vec<Vec<f32>> = result
                        .stems
                        .iter()
                        .map(|(_, b)| compute_waveform(b, 200).peaks)
                        .collect();
                    let mut stem_rms = [0.0f32; 12];
                    for (name, buf) in &result.stems {
                        if let Some(slot_idx) = SLOT_NAMES.iter().position(|&s| s == name) {
                            let n = buf.num_frames();
                            if n > 0 {
                                let ch0 = &buf.channels[0];
                                let ch1 = buf.channels.get(1).unwrap_or(ch0);
                                let step = (n / 16000).max(1);
                                let mut sq = 0.0f64;
                                let mut cnt = 0usize;
                                for i in (0..n).step_by(step) {
                                    sq += (ch0[i] as f64 * ch0[i] as f64
                                        + ch1[i] as f64 * ch1[i] as f64)
                                        * 0.5;
                                    cnt += 1;
                                }
                                stem_rms[slot_idx] = (sq / cnt.max(1) as f64).sqrt() as f32;
                            }
                        }
                    }
                    let _ = tx.send(WorkerMsg::SeparationDone {
                        result,
                        stem_waves,
                        stem_rms,
                        output_dir: out_folder,
                        elapsed: t0.elapsed(),
                    });
                }
                Err(e) => {
                    let _ = tx.send(WorkerMsg::SeparationFailed(e));
                }
            }
        });
    }

    fn active_model_label(&self) -> String {
        if let Some(ref p) = self.custom_ckpt_path {
            p.file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("LOCAL.PT")
                .to_uppercase()
        } else {
            self.selected_model_id.replace('_', "-").to_uppercase()
        }
    }

    fn active_model_layers(&self) -> usize {
        match self.selected_model_id.as_str() {
            "deformer_s" => 6,
            "deformer_m" => 12,
            "deformer_paper" | "deformer_paper_adv" => 8,
            _ => 6,
        }
    }

    fn output_format_short(&self) -> &'static str {
        match self.output_format {
            OutputFormat::WavF32 => "WAV 32F",
            OutputFormat::WavPcm24 => "WAV 24B",
            OutputFormat::Flac24 => "FLAC 24B",
        }
    }

    /// Recompute real PCM oscilloscope, 4096-pt calibrated Hann FFT, DeFormer 3-band
    /// Parseval energy, and L/R stereo goniometer ONLY when playhead / render window moves.
    fn update_live_analysis(&mut self) {
        let Some(ref audio) = self.input_audio else {
            self.live_analysis = LiveFrameAnalysis::default();
            self.last_analysis_bucket = None;
            return;
        };
        let n = audio.num_frames();
        if n == 0 {
            return;
        }
        let target_frame = if self.is_separating {
            if let Some(ref sp) = self.sep_progress {
                let frac = if sp.total_windows > 0 {
                    (sp.window_idx.saturating_sub(1) as f32 / sp.total_windows as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let span_frac = self.trim_start + frac * (self.trim_end - self.trim_start);
                ((span_frac * n as f32) as usize).min(n.saturating_sub(1))
            } else {
                ((self.trim_start * n as f32) as usize).min(n.saturating_sub(1))
            }
        } else {
            let frac = self.player.progress_fraction().clamp(0.0, 1.0);
            ((frac * n as f32) as usize).min(n.saturating_sub(1))
        };

        let bucket = target_frame / 512;
        if self.last_analysis_bucket == Some(bucket) {
            return;
        }
        self.last_analysis_bucket = Some(bucket);
        self.live_analysis = compute_live_frame_analysis(&self.fft_analyzer, audio, target_frame);
    }

    fn draw_unified_workspace(&mut self, ui: &mut egui::Ui) {
        let gap = 10.0;
        let avail = ui.available_size();
        let left_w = ((avail.x - gap) * 0.5).floor().max(420.0);
        let right_w = (avail.x - gap - left_w).max(420.0);
        let top_h = ((avail.y - gap) * 0.46).floor().max(260.0);
        let bot_h = (avail.y - gap - top_h).max(310.0);

        // Zero outer item_spacing so top_h + gap + bot_h == avail.y to the exact pixel
        // (guarantees identical 12px margin at top, bottom, left, and right edges of window!).
        ui.spacing_mut().item_spacing = vec2(0.0, 0.0);

        // ======================== UPPER HALF (50% / 50%) ========================
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
            self.draw_pipeline_panel(ui, vec2(left_w, top_h));
            ui.add_space(gap);
            self.draw_waveform_panel(ui, vec2(right_w, top_h));
        });

        ui.add_space(gap);

        // ======================== LOWER HALF (50% / 50%) ========================
        ui.horizontal_top(|ui| {
            ui.spacing_mut().item_spacing = vec2(0.0, 0.0);
            self.draw_stems_console_panel(ui, vec2(left_w, bot_h));
            ui.add_space(gap);
            self.draw_models_and_engine_panel(ui, vec2(right_w, bot_h));
        });
    }

    fn draw_pipeline_panel(&self, ui: &mut egui::Ui, size: egui::Vec2) {
        let (_, dev_name) = resolve_device(self.device_pref);
        let stage = self
            .sep_progress
            .as_ref()
            .map(|p| &p.stage)
            .unwrap_or(&RenderStage::Idle);
        let win_idx = self.sep_progress.as_ref().map_or(0, |p| p.window_idx);
        let total_wins = self.sep_progress.as_ref().map_or(0, |p| p.total_windows);
        let right_tag = if self.is_separating {
            format!("ACTIVE · WIN {win_idx}/{total_wins}")
        } else {
            format!("{} · {}", dev_name.to_uppercase(), self.precision_short())
        };

        let controls = self.player.snapshot_controls();
        let mut stem_peaks_12 = [0.0f32; 12];
        for (mi, &slot_idx) in self.stem_slot_map.iter().enumerate() {
            if let Some(c) = controls.get(mi) {
                if slot_idx < 12 {
                    stem_peaks_12[slot_idx] = c.peak;
                }
            }
        }

        fui_panel_sized(
            ui,
            size,
            "01",
            "NEURAL PIPELINE",
            &right_tag,
            self.is_separating,
            |ui| {
                let inner = ui.available_size();
                let fname = self
                    .input_path
                    .as_ref()
                    .and_then(|p| p.file_name())
                    .and_then(|s| s.to_str())
                    .unwrap_or("NONE");
                let sr = self.input_audio.as_ref().map_or(44100, |b| b.sample_rate);
                let n_ch = self.input_audio.as_ref().map_or(2, |b| b.num_channels());
                let tel = PipelineTelemetry {
                    time_sec: self.start_instant.elapsed().as_secs_f64(),
                    has_input: self.input_audio.is_some(),
                    input_name: fname,
                    sample_rate: sr,
                    num_channels: n_ch,
                    model_name: &self.active_model_label(),
                    model_layers: self.active_model_layers(),
                    precision_tag: self.precision_short(),
                    output_fmt_tag: self.output_format_short(),
                    active_slots: &self.stem_enabled,
                    is_running: self.is_separating,
                    is_playing: self.player.is_playing(),
                    has_stems: self.has_stems,
                    window_idx: win_idx,
                    total_windows: total_wins,
                    stage,
                    analysis: &self.live_analysis,
                    stem_peaks: &stem_peaks_12,
                    stem_rms: &self.stem_rms,
                };
                paint_neural_pipeline(ui, inner, &tel);
            },
        );
    }

    fn draw_waveform_panel(&mut self, ui: &mut egui::Ui, size: egui::Vec2) {
        let dur = self
            .input_audio
            .as_ref()
            .map_or(0.0, AudioBuffer::duration_secs);
        let playing = self.player.is_playing();
        let src_mode = self.player.source_mode();
        let file_tag = self
            .input_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .map(|f| {
                format!(
                    "{} · {} / {}",
                    truncate_label(f, 22),
                    format_time(self.player.current_secs()),
                    format_time(self.player.total_secs().max(dur))
                )
            })
            .unwrap_or_else(|| "NO FILE".into());

        fui_panel_sized(
            ui,
            size,
            "02",
            "SIGNAL SCOPE & MONITOR",
            &file_tag,
            playing,
            |ui| {
                // Uniform 28px icon transport & file toolbar
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let has_audio = self.input_audio.is_some();
                    if fui_icon_button(
                        ui,
                        28.0,
                        FuiIcon::LoadFile,
                        !has_audio,
                        FuiColors::CRIMSON_DIM,
                        "Load audio or video file",
                    )
                    .clicked()
                        && !self.is_separating
                    {
                        self.open_media_dialog();
                    }
                    if fui_icon_button(
                        ui,
                        28.0,
                        if playing { FuiIcon::Pause } else { FuiIcon::Play },
                        playing,
                        FuiColors::CRIMSON,
                        if playing { "Pause" } else { "Play" },
                    )
                    .clicked()
                        && has_audio
                    {
                        self.player.set_playing(!playing);
                    }
                    if fui_icon_button(
                        ui,
                        28.0,
                        FuiIcon::Stop,
                        false,
                        FuiColors::CRIMSON,
                        "Stop",
                    )
                    .clicked()
                    {
                        self.player.stop();
                    }
                    let lp = self.player.is_looping();
                    if fui_icon_button(
                        ui,
                        28.0,
                        FuiIcon::Loop,
                        lp,
                        FuiColors::CRIMSON_DIM,
                        "Toggle loop",
                    )
                    .clicked()
                    {
                        self.player.set_looping(!lp);
                    }

                    // A/B Source vs Separated Stems monitor toggle
                    if self.has_stems {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = 6.0;
                            if fui_button(
                                ui,
                                "STEMS",
                                68.0,
                                28.0,
                                src_mode == PlaybackSource::Stems,
                                FuiColors::CRIMSON,
                            )
                            .clicked()
                            {
                                self.player.set_source_mode(PlaybackSource::Stems);
                            }
                            if fui_button(
                                ui,
                                "SOURCE",
                                72.0,
                                28.0,
                                src_mode == PlaybackSource::Input,
                                FuiColors::CRIMSON_DIM,
                            )
                            .clicked()
                            {
                                self.player.set_source_mode(PlaybackSource::Input);
                            }
                        });
                    }
                });

                ui.add_space(6.0);

                // Waveform fills ALL remaining vertical space; show telemetry line ONLY when media is loaded.
                let has_audio = self.input_audio.is_some();
                let scope_h = if has_audio {
                    (ui.available_height() - 24.0).max(100.0)
                } else {
                    ui.available_height().max(100.0)
                };
                let scope_w = ui.available_width();
                let playhead = self.player.progress_fraction();
                let ev = paint_detailed_waveform(
                    ui,
                    vec2(scope_w, scope_h),
                    &self.input_wave,
                    &mut self.trim_start,
                    &mut self.trim_end,
                    playhead,
                    dur,
                    egui::Id::unique("scope_drag_mode"),
                );
                if let ScopeInteraction::Seek(frac) = ev {
                    if has_audio {
                        self.player.seek_fraction(frac);
                    }
                }

                if let Some(ref audio) = self.input_audio {
                    ui.add_space(6.0);
                    ui.horizontal(|ui| {
                        let t0 = self.trim_start as f64 * dur;
                        let t1 = self.trim_end as f64 * dur;
                        let span = (t1 - t0).max(0.0);
                        let est_wins = ((span * 44100.0
                            / (176400.0 * (1.0 - self.overlap as f64)))
                            .ceil() as usize)
                            .max(1);
                        ui.label(
                            RichText::new(format!(
                                "IN {}  OUT {}  SPAN {}  ·  {} HZ  {}CH  ·  ~{} WINDOWS",
                                format_time(t0),
                                format_time(t1),
                                format_time(span),
                                audio.sample_rate,
                                audio.num_channels(),
                                est_wins
                            ))
                            .font(font_regular(11.0))
                            .color(FuiColors::TEXT_SECONDARY),
                        );
                    });
                }
            },
        );
    }

    fn draw_stems_console_panel(&mut self, ui: &mut egui::Ui, size: egui::Vec2) {
        let active_cnt = self.stem_enabled.iter().filter(|&&b| b).count();
        let right_tag = if self.has_stems {
            format!("LIVE MIXER · {}HZ", self.player.output_sr)
        } else {
            format!("{active_cnt:02}/12 TARGETS")
        };

        fui_panel_sized(
            ui,
            size,
            "03",
            "12-STEM MATRIX & MIXER",
            &right_tag,
            self.has_stems && self.player.is_playing(),
            |ui| {
                // Uniform 28px preset & export bar: equal-sized full-label buttons flush edge-to-edge
                ui.horizontal(|ui| {
                    let gap = 6.0;
                    ui.spacing_mut().item_spacing.x = gap;
                    let row_w = ui.available_width();
                    let open_w = if self.last_output_dir.is_some() {
                        82.0
                    } else {
                        0.0
                    };
                    let export_w = if self.has_stems { 94.0 } else { 0.0 };
                    let right_total = open_w
                        + export_w
                        + if open_w > 0.0 { gap } else { 0.0 }
                        + if export_w > 0.0 { gap } else { 0.0 };
                    let presets_avail = (row_w - right_total).max(360.0);

                    let presets: [(&str, f32, [bool; 12]); 5] = [
                        ("ALL STEMS", 82.0, [true; 12]),
                        (
                            "VOCALS",
                            64.0,
                            [
                                false, false, true, false, false, false, false, false, false,
                                false, false, false,
                            ],
                        ),
                        (
                            "INSTRUMENTAL",
                            104.0,
                            [
                                true, true, false, true, true, true, true, true, true, true, true,
                                true,
                            ],
                        ),
                        (
                            "DRUMS + BASS",
                            104.0,
                            [
                                true, true, false, false, false, false, false, false, false, false,
                                false, false,
                            ],
                        ),
                        (
                            "GUITARS",
                            68.0,
                            [
                                false, false, false, false, true, true, false, false, false, false,
                                false, false,
                            ],
                        ),
                    ];
                    let equal_w = ((presets_avail - gap * 4.0) / 5.0).floor();
                    let use_equal = equal_w >= 106.0;
                    let min_sum: f32 = presets.iter().map(|p| p.1).sum();
                    let slack = (presets_avail - gap * 4.0 - min_sum).max(0.0);

                    let mut used_w = 0.0f32;
                    for (i, (lbl, min_w, mask)) in presets.iter().enumerate() {
                        let w = if i == 4 {
                            (presets_avail - gap * 4.0 - used_w).max(*min_w)
                        } else if use_equal {
                            equal_w
                        } else {
                            (min_w + slack * (*min_w / min_sum)).floor()
                        };
                        used_w += w;
                        let active = self.stem_enabled == *mask;
                        if fui_button(ui, lbl, w, 28.0, active, FuiColors::CRIMSON_DIM).clicked() {
                            self.stem_enabled = *mask;
                        }
                    }

                    if right_total > 0.0 {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            if let Some(ref dir) = self.last_output_dir {
                                if fui_button(
                                    ui,
                                    "OPEN DIR",
                                    open_w,
                                    28.0,
                                    false,
                                    FuiColors::CRIMSON_DIM,
                                )
                                .clicked()
                                {
                                    let _ = open::that(dir);
                                }
                            }
                            if self.has_stems
                                && fui_button(
                                    ui,
                                    "EXPORT MIX",
                                    export_w,
                                    28.0,
                                    false,
                                    FuiColors::CRIMSON,
                                )
                                .clicked()
                            {
                                if let Some(mix) = self.player.render_mixdown() {
                                    let save_base = self
                                        .last_output_dir
                                        .clone()
                                        .unwrap_or_else(|| self.resolved_output_folder());
                                    if let Some(path) = rfd::FileDialog::new()
                                        .set_directory(&save_base)
                                        .set_file_name(format!(
                                            "mixdown.{}",
                                            self.output_format.extension()
                                        ))
                                        .save_file()
                                    {
                                        match write_audio(&path, &mix, self.output_format) {
                                            Ok(()) => {
                                                self.status_line =
                                                    format!("EXPORTED -> {}", path.display());
                                                self.push_log(self.status_line.clone());
                                            }
                                            Err(e) => self.push_log(format!("EXPORT ERROR: {e}")),
                                        }
                                    }
                                }
                            }
                        });
                    }
                });

                ui.add_space(6.0);

                // 12 uniform stem rows — sized so ALL 12 fit cleanly without scrolling!
                let controls = self.player.snapshot_controls();
                let playhead = self.player.progress_fraction();
                let avail_h = ui.available_height();
                let row_gap = 2.0;
                let row_h = ((avail_h - row_gap * 11.0) / 12.0).floor().max(22.0);

                egui::ScrollArea::vertical()
                    .auto_shrink([false, false])
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing.y = row_gap;
                        for (slot_idx, slot_name) in SLOT_NAMES.iter().enumerate() {
                            let enabled = self.stem_enabled[slot_idx];
                            let mixer_idx = self
                                .stem_slot_map
                                .iter()
                                .position(|&s| s == slot_idx);

                            let (mut gain, mut mute, mut solo, peak) = mixer_idx
                                .and_then(|mi| controls.get(mi))
                                .map(|c| (c.gain, c.mute, c.solo, c.peak))
                                .unwrap_or((1.0, false, false, 0.0));
                            let mut changed = false;

                            let row_w = ui.available_width();
                            ui.allocate_ui_with_layout(
                                vec2(row_w, row_h),
                                egui::Layout::left_to_right(egui::Align::Center),
                                |ui| {
                                    ui.spacing_mut().item_spacing.x = 6.0;

                                    // 1. Uniform stem slot toggle button (138px fits 08 PITCHED_PERC cleanly)
                                    let btn_h = row_h.clamp(22.0, 30.0);
                                    let lbl =
                                        format!("{:02} {}", slot_idx + 1, slot_name.to_uppercase());
                                    if fui_button(
                                        ui,
                                        &lbl,
                                        138.0,
                                        btn_h,
                                        enabled,
                                        FuiColors::CRIMSON_DIM,
                                    )
                                    .clicked()
                                    {
                                        self.stem_enabled[slot_idx] = !enabled;
                                    }

                                    // 2. Solo / Mute uniform square buttons
                                    let has_this = mixer_idx.is_some();
                                    ui.add_enabled_ui(has_this, |ui| {
                                        if fui_button(
                                            ui,
                                            "S",
                                            26.0,
                                            btn_h,
                                            solo,
                                            FuiColors::CRIMSON,
                                        )
                                        .clicked()
                                        {
                                            solo = !solo;
                                            changed = true;
                                        }
                                        if fui_button(ui, "M", 26.0, btn_h, mute, FuiColors::AMBER)
                                            .clicked()
                                        {
                                            mute = !mute;
                                            changed = true;
                                        }

                                        // 3. Gain slider + %
                                        if ui
                                            .add_sized(
                                                vec2(84.0, btn_h),
                                                egui::Slider::new(&mut gain, 0.0..=1.5)
                                                    .show_value(false),
                                            )
                                            .changed()
                                        {
                                            changed = true;
                                        }
                                        ui.add_sized(
                                            vec2(38.0, btn_h),
                                            egui::Label::new(
                                                RichText::new(format!("{:>3.0}%", gain * 100.0))
                                                    .font(font_regular(11.0))
                                                    .color(if has_this {
                                                        FuiColors::TEXT_SECONDARY
                                                    } else {
                                                        FuiColors::TEXT_MUTED
                                                    }),
                                            ),
                                        );
                                    });

                                    // 4. Segmented Peak Meter
                                    let (m_rect, _) = ui.allocate_exact_size(
                                        vec2(64.0, (btn_h * 0.55).max(10.0)),
                                        egui::Sense::hover(),
                                    );
                                    paint_segmented_meter(
                                        ui.painter(),
                                        m_rect,
                                        10,
                                        peak.min(1.0),
                                        FuiColors::CRIMSON_GLOW,
                                    );

                                    // 5. Mini stem waveform lane (fills remaining width!)
                                    let w_avail = ui.available_width().max(48.0);
                                    let (w_rect, w_resp) = ui.allocate_exact_size(
                                        vec2(w_avail, btn_h),
                                        egui::Sense::click(),
                                    );
                                    let p = ui.painter_at(w_rect);
                                    p.rect_filled(w_rect, 0.0, FuiColors::VOID);
                                    p.rect_stroke(
                                        w_rect,
                                        0.0,
                                        Stroke::new(1.0, FuiColors::GRID_MAJOR),
                                        egui::StrokeKind::Inside,
                                    );

                                    if let Some(mi) = mixer_idx {
                                        if let Some(peaks) = self.stem_waves.get(mi) {
                                            paint_mini_stem_waveform(
                                                &p, w_rect, peaks, playhead, mute, solo,
                                            );
                                        }
                                        if w_resp.clicked() {
                                            if let Some(pt) = w_resp.interact_pointer_pos() {
                                                let f = ((pt.x - w_rect.left())
                                                    / w_rect.width().max(1.0))
                                                .clamp(0.0, 1.0);
                                                self.player.set_source_mode(PlaybackSource::Stems);
                                                self.player.seek_fraction(f);
                                            }
                                        }
                                    }
                                },
                            );

                            if changed {
                                if let Some(mi) = mixer_idx {
                                    self.player.update_control(mi, gain, mute, solo);
                                }
                            }
                        }
                    });
            },
        );
    }

    fn draw_models_and_engine_panel(&mut self, ui: &mut egui::Ui, size: egui::Vec2) {
        let right_tag = if self.is_separating {
            self.status_line.clone()
        } else if self.downloading_model.is_some() {
            "DOWNLOADING...".into()
        } else {
            self.status_line.clone()
        };

        fui_panel_sized(
            ui,
            size,
            "04",
            "ENGINE & TELEMETRY",
            &right_tag,
            self.is_separating || self.downloading_model.is_some(),
            |ui| {
                let panel_w = ui.available_width();
                let gap = 6.0;
                let lbl_w = 82.0;
                ui.spacing_mut().item_spacing.y = 8.0;

                // Measure remaining width *inside* `ui.horizontal` right after Label so NO button
                // can ever overflow or get clipped at the right edge of the panel!
                let param_row =
                    |ui: &mut egui::Ui, label: &str, body: &mut dyn FnMut(&mut egui::Ui, f32)| {
                        ui.horizontal(|ui| {
                            ui.spacing_mut().item_spacing.x = gap;
                            ui.add_sized(
                                vec2(lbl_w, 28.0),
                                egui::Label::new(
                                    RichText::new(label)
                                        .font(font_bold(11.5))
                                        .color(FuiColors::TEXT_SECONDARY),
                                ),
                            );
                            let avail = (ui.available_width() - 2.0).max(160.0);
                            body(ui, avail);
                        });
                    };

                // ---------------- MODEL DROPDOWN + INLINE DOWNLOAD ----------------
                let selected_spec = find_model(&self.selected_model_id);
                let is_installed = selected_spec
                    .map(|s| is_model_installed(&self.models_dir, s))
                    .unwrap_or(false);
                let is_dl = self.downloading_model.as_deref() == Some(self.selected_model_id.as_str());

                param_row(ui, "MODEL", &mut |ui, w| {
                    let action_w = if is_dl { 84.0 } else { 108.0 };
                    let combo_w = (w - action_w - gap).max(150.0);
                    let model_tier = |id: &str| -> (&'static str, &'static str) {
                        match id {
                            "deformer_m" => ("MAX", "SLOW"),
                            "deformer_s" => ("HIGH", "FAST"),
                            "deformer_paper_adv" => ("MED+", "FAST"),
                            _ => ("STD", "FAST"),
                        }
                    };
                    let selected_txt = if let Some(spec) = selected_spec {
                        let (qual, spd) = model_tier(spec.id);
                        format!(
                            "{} · {:.0}MB · {qual} / {spd}",
                            spec.id.replace('_', "-").to_uppercase(),
                            spec.approx_size_bytes as f64 / 1e6,
                        )
                    } else {
                        self.active_model_label()
                    };

                    ui.scope(|ui| {
                        ui.spacing_mut().interact_size.y = 28.0;
                        ui.spacing_mut().button_padding = vec2(8.0, 6.0);
                        egui::ComboBox::from_id_salt("engine_model_dropdown")
                            .width(combo_w)
                            .height(220.0)
                            .selected_text(
                                RichText::new(selected_txt)
                                    .font(font_regular(12.0))
                                    .color(FuiColors::TEXT_PRIMARY),
                            )
                            .show_ui(ui, |ui| {
                                for m in OFFICIAL_MODELS {
                                    let ok = is_model_installed(&self.models_dir, m);
                                    let tag = if ok { "READY" } else { "GET  " };
                                    let (qual, spd) = model_tier(m.id);
                                    let label = format!(
                                        "{tag}  {:<18} {:>3.0}MB · QUALITY {:<4} · {spd}",
                                        m.id.replace('_', "-").to_uppercase(),
                                        m.approx_size_bytes as f64 / 1e6,
                                        qual,
                                    );
                                    if ui
                                        .selectable_label(
                                            self.custom_ckpt_path.is_none()
                                                && self.selected_model_id == m.id,
                                            RichText::new(label).font(font_regular(11.5)),
                                        )
                                        .clicked()
                                    {
                                        self.selected_model_id = m.id.to_string();
                                        self.custom_ckpt_path = None;
                                    }
                                }
                            });
                    });

                    if is_dl {
                        if fui_button(ui, "CANCEL", action_w, 28.0, true, FuiColors::CRIMSON)
                            .clicked()
                        {
                            if let Some(ref f) = self.download_cancel {
                                f.store(true, Ordering::Relaxed);
                            }
                        }
                    } else if is_installed {
                        let del_w = 50.0;
                        let rdy_w = action_w - del_w - gap;
                        ui.add_sized(
                            vec2(rdy_w, 28.0),
                            egui::Label::new(
                                RichText::new("READY")
                                    .font(font_bold(11.5))
                                    .color(FuiColors::READY_GREEN),
                            ),
                        );
                        if fui_button(ui, "DEL", del_w, 28.0, false, FuiColors::CRIMSON_DIM)
                            .clicked()
                        {
                            if let Some(spec) = selected_spec {
                                let _ = fs::remove_file(model_path(&self.models_dir, spec));
                                self.push_log(format!("DELETED {}", spec.filename));
                            }
                        }
                    } else {
                        let can_dl = self.downloading_model.is_none();
                        ui.add_enabled_ui(can_dl, |ui| {
                            if fui_button(
                                ui,
                                "DOWNLOAD",
                                action_w,
                                28.0,
                                true,
                                FuiColors::CRIMSON,
                            )
                            .clicked()
                            {
                                let id = self.selected_model_id.clone();
                                self.start_download(&id);
                            }
                        });
                    }
                });

                // Inline animated download progress bar whenever a model is downloading!
                if let Some(ref dl_id) = self.downloading_model.clone() {
                    if let Some(dp) = self.download_progress {
                        let frac = if dp.total_bytes > 0 {
                            dp.downloaded_bytes as f32 / dp.total_bytes as f32
                        } else {
                            0.0
                        };
                        let pulse = ((self.start_instant.elapsed().as_secs_f32() * 4.0).sin() * 0.5
                            + 0.5)
                            .clamp(0.25, 1.0);
                        param_row(ui, "FETCH", &mut |ui, w| {
                            let info_w = 156.0;
                            let bar_w = (w - info_w - gap).max(80.0);
                            let (r, _) =
                                ui.allocate_exact_size(vec2(bar_w, 14.0), egui::Sense::hover());
                            paint_segmented_meter(
                                ui.painter(),
                                r,
                                22,
                                frac,
                                FuiColors::CRIMSON_GLOW,
                            );
                            ui.add_sized(
                                vec2(info_w, 20.0),
                                egui::Label::new(
                                    RichText::new(format!(
                                        "{} {:.0}/{:.0}MB ({:.0}%)",
                                        dl_id.to_uppercase(),
                                        dp.downloaded_bytes as f64 / 1e6,
                                        dp.total_bytes as f64 / 1e6,
                                        frac * 100.0
                                    ))
                                    .font(font_bold(11.0))
                                    .color(Color32::from_rgba_unmultiplied(
                                        255,
                                        (130.0 + 125.0 * pulse) as u8,
                                        (130.0 + 125.0 * pulse) as u8,
                                        255,
                                    )),
                                ),
                            );
                        });
                    }
                }

                // ---------------- ENGINE PARAMETERS (EXACT PIXEL-FLUSH ROWS) ----------------
                param_row(ui, "DEVICE", &mut |ui, w| {
                    let b0 = ((w - gap) * 0.5).floor();
                    let b1 = w - gap - b0;
                    if fui_button(
                        ui,
                        "AUTO GPU",
                        b0,
                        28.0,
                        self.device_pref != DevicePreference::Cpu,
                        FuiColors::CRIMSON_DIM,
                    )
                    .clicked()
                    {
                        self.device_pref = DevicePreference::Auto;
                    }
                    if fui_button(
                        ui,
                        "CPU FLEX",
                        b1,
                        28.0,
                        self.device_pref == DevicePreference::Cpu,
                        FuiColors::CRIMSON_DIM,
                    )
                    .clicked()
                    {
                        self.device_pref = DevicePreference::Cpu;
                    }
                });

                param_row(ui, "PRECISION", &mut |ui, w| {
                    let bw = ((w - gap * 2.0) / 3.0).floor();
                    let last = w - gap * 2.0 - bw * 2.0;
                    for (i, (prec, lbl)) in [
                        (Precision::F16, "FP16"),
                        (Precision::BF16, "BF16"),
                        (Precision::F32, "FP32"),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let width = if i == 2 { last } else { bw };
                        if fui_button(
                            ui,
                            lbl,
                            width,
                            28.0,
                            self.precision == prec,
                            FuiColors::CRIMSON_DIM,
                        )
                        .clicked()
                        {
                            self.precision = prec;
                        }
                    }
                });

                param_row(ui, "OVERLAP", &mut |ui, w| {
                    let bw = ((w - gap * 3.0) / 4.0).floor();
                    let last = w - gap * 3.0 - bw * 3.0;
                    for (i, &(val, lbl)) in
                        [(0.0f32, "0%"), (0.25, "25%"), (0.5, "50%"), (0.75, "75%")]
                            .iter()
                            .enumerate()
                    {
                        let width = if i == 3 { last } else { bw };
                        if fui_button(
                            ui,
                            lbl,
                            width,
                            28.0,
                            (self.overlap - val).abs() < 0.01,
                            FuiColors::CRIMSON_DIM,
                        )
                        .clicked()
                        {
                            self.overlap = val;
                        }
                    }
                });

                param_row(ui, "FORMAT", &mut |ui, w| {
                    let bw = ((w - gap * 2.0) / 3.0).floor();
                    let last = w - gap * 2.0 - bw * 2.0;
                    for (i, (fmt, lbl)) in [
                        (OutputFormat::WavF32, "WAV 32F"),
                        (OutputFormat::WavPcm24, "WAV 24B"),
                        (OutputFormat::Flac24, "FLAC 24B"),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let width = if i == 2 { last } else { bw };
                        if fui_button(
                            ui,
                            lbl,
                            width,
                            28.0,
                            self.output_format == fmt,
                            FuiColors::CRIMSON_DIM,
                        )
                        .clicked()
                        {
                            self.output_format = fmt;
                        }
                    }
                });

                let out_display = if let Some(ref custom) = self.custom_output_dir {
                    truncate_label(&custom.display().to_string(), 26)
                } else if self.input_path.is_some() {
                    let folder = self.resolved_output_folder();
                    truncate_label(
                        folder
                            .file_name()
                            .and_then(|s| s.to_str())
                            .unwrap_or("<file>_stems"),
                        28,
                    )
                } else {
                    "<filename>_stems (next to file)".into()
                };
                let open_target = self
                    .last_output_dir
                    .clone()
                    .or_else(|| self.custom_output_dir.clone())
                    .or_else(|| {
                        self.input_path
                            .as_ref()
                            .and_then(|p| p.parent())
                            .map(PathBuf::from)
                    })
                    .unwrap_or_else(default_output_dir);

                param_row(ui, "OUTPUT", &mut |ui, w| {
                    let has_custom = self.custom_output_dir.is_some();
                    let browse_w = 72.0;
                    let auto_w = 54.0;
                    let open_w = 60.0;
                    let btns_total = if has_custom {
                        browse_w + auto_w + open_w + gap * 3.0
                    } else {
                        browse_w + open_w + gap * 2.0
                    };
                    let txt_w = (w - btns_total).max(60.0);

                    let (r, _) = ui.allocate_exact_size(vec2(txt_w, 28.0), egui::Sense::hover());
                    let p = ui.painter();
                    p.rect_filled(r, 0.0, FuiColors::VOID);
                    p.rect_stroke(
                        r,
                        0.0,
                        Stroke::new(1.0, FuiColors::BORDER),
                        egui::StrokeKind::Inside,
                    );
                    p.text(
                        pos2(r.left() + 8.0, r.center().y),
                        egui::Align2::LEFT_CENTER,
                        &out_display,
                        font_regular(11.0),
                        FuiColors::TEXT_SECONDARY,
                    );

                    if fui_button(
                        ui,
                        "BROWSE",
                        browse_w,
                        28.0,
                        has_custom,
                        FuiColors::CRIMSON_DIM,
                    )
                    .clicked()
                    {
                        if let Some(dir) = rfd::FileDialog::new().pick_folder() {
                            self.custom_output_dir = Some(dir);
                        }
                    }
                    if has_custom
                        && fui_button(ui, "AUTO", auto_w, 28.0, false, FuiColors::CRIMSON_DIM)
                            .clicked()
                    {
                        self.custom_output_dir = None;
                    }
                    if fui_button(ui, "OPEN", open_w, 28.0, false, FuiColors::CRIMSON_DIM).clicked()
                    {
                        let _ = fs::create_dir_all(&open_target);
                        let _ = open::that(&open_target);
                    }
                });

                // ---------------- EXECUTE / ABORT ACTION BAR ----------------
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = gap;
                    let settings_w = 32.0;
                    if self.is_separating {
                        let frac = self
                            .sep_progress
                            .as_ref()
                            .map(|p| {
                                if p.total_windows > 0 {
                                    p.window_idx as f32 / p.total_windows as f32
                                } else {
                                    0.0
                                }
                            })
                            .unwrap_or(0.0);
                        let abort_w = 116.0;
                        let bar_w =
                            (panel_w - abort_w - settings_w - gap * 2.0 - 2.0).max(100.0);
                        let (r, _) =
                            ui.allocate_exact_size(vec2(bar_w, 32.0), egui::Sense::hover());
                        let p = ui.painter();
                        p.rect_filled(r, 0.0, FuiColors::VOID);
                        p.rect_stroke(
                            r,
                            0.0,
                            Stroke::new(1.0, FuiColors::CRIMSON),
                            egui::StrokeKind::Inside,
                        );
                        paint_segmented_meter(p, r.shrink(6.0), 28, frac, FuiColors::CRIMSON_GLOW);

                        let abort = egui::Button::new(
                            RichText::new("■ ABORT")
                                .font(font_bold(12.0))
                                .color(Color32::WHITE),
                        )
                        .fill(FuiColors::CRIMSON)
                        .stroke(Stroke::new(1.0, FuiColors::CRIMSON_GLOW));
                        if ui.add_sized(vec2(abort_w, 32.0), abort).clicked() {
                            if let Some(ref flag) = self.sep_cancel {
                                flag.store(true, Ordering::Relaxed);
                                self.push_log("ABORT SIGNAL SENT");
                            }
                        }
                    } else {
                        let can_run =
                            self.input_audio.is_some() && self.active_checkpoint_path().is_some();
                        let run_w = (panel_w - settings_w - gap - 2.0).max(120.0);
                        let run_btn = egui::Button::new(
                            RichText::new("▶ SEPARATE STEMS")
                                .font(font_bold(12.0))
                                .color(if can_run {
                                    Color32::WHITE
                                } else {
                                    FuiColors::TEXT_MUTED
                                }),
                        )
                        .fill(if can_run {
                            FuiColors::CRIMSON
                        } else {
                            FuiColors::SURFACE
                        })
                        .stroke(Stroke::new(
                            1.0,
                            if can_run {
                                FuiColors::CRIMSON_GLOW
                            } else {
                                FuiColors::BORDER
                            },
                        ));
                        if ui.add_sized(vec2(run_w, 32.0), run_btn).clicked() {
                            self.start_separation();
                        }
                    }

                    if fui_icon_button(
                        ui,
                        settings_w,
                        FuiIcon::Settings,
                        self.show_settings,
                        FuiColors::CRIMSON_DIM,
                        "Engine & UI Settings",
                    )
                    .clicked()
                    {
                        self.show_settings = !self.show_settings;
                    }
                });

                // ---------------- INLINE TELEMETRY LOG ----------------
                let log_h = ui.available_height().max(46.0);
                let (log_rect, _) =
                    ui.allocate_exact_size(vec2(panel_w - 2.0, log_h), egui::Sense::hover());
                let p = ui.painter().clone();
                p.rect_filled(log_rect, 0.0, FuiColors::VOID);
                p.rect_stroke(
                    log_rect,
                    0.0,
                    Stroke::new(1.0, FuiColors::BORDER),
                    egui::StrokeKind::Inside,
                );
                let log_inner = log_rect.shrink2(vec2(8.0, 6.0));
                let mut log_ui = ui.new_child(
                    egui::UiBuilder::new()
                        .max_rect(log_inner)
                        .layout(egui::Layout::top_down(egui::Align::Min)),
                );
                log_ui.set_clip_rect(log_inner);
                egui::ScrollArea::vertical()
                    .stick_to_bottom(true)
                    .auto_shrink([false, false])
                    .show(&mut log_ui, |ui| {
                        for line in &self.logs {
                            ui.label(
                                RichText::new(line)
                                    .font(font_regular(11.0))
                                    .color(
                                        if line.contains("ERROR") || line.contains("ABORT") {
                                            FuiColors::CRIMSON_GLOW
                                        } else {
                                            FuiColors::TEXT_SECONDARY
                                        },
                                    ),
                            );
                        }
                    });
            },
        );
    }

    fn precision_short(&self) -> &'static str {
        match self.precision {
            Precision::F16 => "FP16",
            Precision::BF16 => "BF16",
            Precision::F32 => "FP32",
        }
    }

    fn open_media_dialog(&mut self) {
        if let Some(path) = rfd::FileDialog::new()
            .add_filter(
                "Audio & Video",
                &[
                    "mp3", "wav", "flac", "m4a", "ogg", "aac", "aiff", "caf", "mp4", "mov", "mkv",
                    "webm", "m4v", "avi",
                ],
            )
            .pick_file()
        {
            self.load_media_file(path);
        }
    }

    fn handle_file_drops(&mut self, ctx: &egui::Context) {
        let hovered = ctx.input(|i| !i.raw.hovered_files.is_empty());
        if hovered {
            let screen = ctx.viewport_rect();
            let painter = ctx.layer_painter(egui::LayerId::new(
                egui::Order::Foreground,
                egui::Id::unique("drop_overlay"),
            ));
            painter.rect_filled(screen, 0.0, Color32::from_rgba_unmultiplied(6, 7, 9, 220));
            painter.rect_stroke(
                screen.shrink(16.0),
                0.0,
                Stroke::new(2.0, FuiColors::CRIMSON),
                egui::StrokeKind::Inside,
            );
            painter.text(
                screen.center(),
                egui::Align2::CENTER_CENTER,
                "DROP AUDIO OR VIDEO FILE",
                font_bold(18.0),
                FuiColors::TEXT_PRIMARY,
            );
        }

        let dropped: Vec<PathBuf> = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .collect()
        });
        if let Some(first) = dropped.into_iter().next() {
            if first
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("pt") || e.eq_ignore_ascii_case("pth"))
            {
                self.custom_ckpt_path = Some(first.clone());
                self.push_log(format!("LOCAL CHECKPOINT: {}", first.display()));
            } else {
                self.load_media_file(first);
            }
        }
    }
    fn draw_settings_modal(&mut self, ctx: &egui::Context) {
        let screen = ctx.viewport_rect();
        let mut open = self.show_settings;

        // Dimmed interactive scrim on Order::Middle; clicking outside closes modal
        egui::Area::new(egui::Id::unique("settings_scrim_area"))
            .order(egui::Order::Middle)
            .fixed_pos(screen.min)
            .show(ctx, |ui| {
                let (r, resp) = ui.allocate_exact_size(screen.size(), egui::Sense::click());
                ui.painter()
                    .rect_filled(r, 0.0, Color32::from_rgba_unmultiplied(4, 5, 8, 200));
                if resp.clicked() {
                    open = false;
                }
            });

        let modal_w = 640.0_f32.min(screen.width() - 48.0);
        egui::Window::new("settings_modal")
            .order(egui::Order::Foreground)
            .title_bar(false)
            .resizable(false)
            .collapsible(false)
            .anchor(egui::Align2::CENTER_CENTER, vec2(0.0, 0.0))
            .fixed_size(vec2(modal_w, 0.0))
            .frame(
                egui::Frame::NONE
                    .fill(FuiColors::PANEL)
                    .stroke(Stroke::new(1.0, FuiColors::BORDER_BRIGHT))
                    .inner_margin(egui::Margin::ZERO),
            )
            .show(ctx, |ui| {
                ui.spacing_mut().item_spacing = vec2(0.0, 0.0);

                // ---------------- TOP FUI HEADER BAR ----------------
                let (hdr_rect, _) =
                    ui.allocate_exact_size(vec2(modal_w, 32.0), egui::Sense::hover());
                {
                    let p = ui.painter();
                    p.rect_filled(hdr_rect, 0.0, FuiColors::SURFACE);
                    p.line_segment(
                        [hdr_rect.left_bottom(), hdr_rect.right_bottom()],
                        Stroke::new(1.0, FuiColors::BORDER),
                    );
                    p.text(
                        pos2(hdr_rect.left() + 14.0, hdr_rect.center().y),
                        egui::Align2::LEFT_CENTER,
                        "05 ENGINE & UI SETTINGS",
                        font_bold(12.0),
                        FuiColors::TEXT_PRIMARY,
                    );
                    p.text(
                        pos2(hdr_rect.right() - 14.0, hdr_rect.center().y),
                        egui::Align2::RIGHT_CENTER,
                        "ESC TO CLOSE",
                        font_regular(10.5),
                        FuiColors::TEXT_MUTED,
                    );
                }

                // ---------------- BODY ----------------
                let pad = 14.0;
                let inner_w = modal_w - pad * 2.0;
                let gap = 6.0;

                egui::Frame::NONE
                    .inner_margin(egui::Margin::same(pad as i8))
                    .show(ui, |ui| {
                        ui.spacing_mut().item_spacing = vec2(gap, gap);

                        // Live runtime hardware telemetry strip (2 clean rows)
                        let gui_adapter = self
                            .gui_adapter_label
                            .lock()
                            .map(|g| g.clone())
                            .unwrap_or_else(|_| "AUTO".to_string());
                        let (_, compute_name) = resolve_device(self.device_pref);
                        let (info_rect, _) =
                            ui.allocate_exact_size(vec2(inner_w, 48.0), egui::Sense::hover());
                        {
                            let p = ui.painter();
                            p.rect_filled(info_rect, 0.0, FuiColors::VOID);
                            p.rect_stroke(
                                info_rect,
                                0.0,
                                Stroke::new(1.0, FuiColors::BORDER),
                                egui::StrokeKind::Inside,
                            );
                            let label_x = info_rect.left() + 12.0;
                            let val_x = info_rect.left() + 126.0;
                            let y1 = info_rect.top() + 15.0;
                            let y2 = info_rect.top() + 33.0;
                            p.text(
                                pos2(label_x, y1),
                                egui::Align2::LEFT_CENTER,
                                "COMPUTE",
                                font_bold(10.5),
                                FuiColors::TEXT_MUTED,
                            );
                            p.text(
                                pos2(val_x, y1),
                                egui::Align2::LEFT_CENTER,
                                compute_name,
                                font_regular(11.0),
                                FuiColors::TEXT_PRIMARY,
                            );
                            p.text(
                                pos2(label_x, y2),
                                egui::Align2::LEFT_CENTER,
                                "GUI RENDERER",
                                font_bold(10.5),
                                FuiColors::TEXT_MUTED,
                            );
                            p.text(
                                pos2(val_x, y2),
                                egui::Align2::LEFT_CENTER,
                                truncate_label(&gui_adapter, 54),
                                font_regular(11.0),
                                FuiColors::TEXT_SECONDARY,
                            );
                        }

                        ui.add_space(4.0);

                        let mut changed = false;
                        let setting_card = |ui: &mut egui::Ui,
                                            title: &str,
                                            desc: &str,
                                            value: &mut bool|
                         -> bool {
                            let row_h = 54.0;
                            let (card_rect, _) =
                                ui.allocate_exact_size(vec2(inner_w, row_h), egui::Sense::hover());
                            let p = ui.painter();
                            p.rect_filled(card_rect, 0.0, FuiColors::VOID);
                            p.rect_stroke(
                                card_rect,
                                0.0,
                                Stroke::new(1.0, FuiColors::BORDER),
                                egui::StrokeKind::Inside,
                            );
                            // Left crimson accent bar when active
                            if *value {
                                p.rect_filled(
                                    egui::Rect::from_min_max(
                                        card_rect.min,
                                        pos2(card_rect.left() + 2.0, card_rect.bottom()),
                                    ),
                                    0.0,
                                    FuiColors::CRIMSON,
                                );
                            }
                            p.text(
                                pos2(card_rect.left() + 12.0, card_rect.top() + 18.0),
                                egui::Align2::LEFT_CENTER,
                                title,
                                font_bold(12.0),
                                FuiColors::TEXT_PRIMARY,
                            );
                            p.text(
                                pos2(card_rect.left() + 12.0, card_rect.top() + 36.0),
                                egui::Align2::LEFT_CENTER,
                                desc,
                                font_regular(11.0),
                                FuiColors::TEXT_SECONDARY,
                            );

                            // Vertically centered ON / OFF button flush with right edge
                            let btn_w = 78.0;
                            let btn_h = 28.0;
                            let btn_rect = egui::Rect::from_min_size(
                                pos2(
                                    card_rect.right() - 12.0 - btn_w,
                                    card_rect.center().y - btn_h * 0.5,
                                ),
                                vec2(btn_w, btn_h),
                            );
                            let mut btn_ui = ui.new_child(
                                egui::UiBuilder::new()
                                    .max_rect(btn_rect)
                                    .layout(egui::Layout::left_to_right(egui::Align::Center)),
                            );
                            let label = if *value { "ON" } else { "OFF" };
                            if fui_button(
                                &mut btn_ui,
                                label,
                                btn_w,
                                btn_h,
                                *value,
                                FuiColors::CRIMSON,
                            )
                            .clicked()
                            {
                                *value = !*value;
                                true
                            } else {
                                false
                            }
                        };

                        // On macOS GPU, native Apple MPSGraph fuses ops automatically; custom
                        // CubeCL kernels apply on Windows/Linux (Vulkan/CUDA) or when
                        // DEFORMATOR_USE_CUBECL=1 is explicitly set on macOS.
                        let show_fused_toggle = !cfg!(target_os = "macos")
                            || std::env::var_os("DEFORMATOR_USE_CUBECL").is_some();
                        if show_fused_toggle
                            && setting_card(
                                ui,
                                "CUSTOM FUSED KERNELS",
                                "Fused CubeCL GPU ops (RMSNorm+FIS-RoPE, GroupNorm1+SiLU) · live toggle",
                                &mut self.settings.fused_kernels,
                            )
                        {
                            changed = true;
                            self.push_log(format!(
                                "FUSED KERNELS: {}",
                                if self.settings.fused_kernels {
                                    "ENABLED"
                                } else {
                                    "DISABLED (STANDARD OPS)"
                                }
                            ));
                        }

                        #[cfg(not(target_os = "macos"))]
                        if setting_card(
                            ui,
                            "GUI ON CPU (ZERO GPU CONTENTION)",
                            "Render UI on CPU (WARP / llvmpipe) so Vulkan/CUDA gets 100% GPU · restart",
                            &mut self.settings.gui_cpu_renderer,
                        ) {
                            changed = true;
                            self.settings_restart_needed = true;
                            self.push_log(format!(
                                "GUI CPU RENDERER: {} (RESTART TO APPLY)",
                                if self.settings.gui_cpu_renderer {
                                    "ON"
                                } else {
                                    "OFF"
                                }
                            ));
                        }

                        #[cfg(not(target_os = "macos"))]
                        if setting_card(
                            ui,
                            "PREFER DISCRETE GPU",
                            "Target DiscreteGpu(0) on Vulkan so laptops never pick Intel/AMD iGPU",
                            &mut self.settings.prefer_discrete_gpu,
                        ) {
                            changed = true;
                            if let Ok(mut guard) = self.cached_model.lock() {
                                *guard = None;
                            }
                            self.push_log(format!(
                                "PREFER DISCRETE GPU: {}",
                                if self.settings.prefer_discrete_gpu {
                                    "ON"
                                } else {
                                    "OFF"
                                }
                            ));
                        }

                        if setting_card(
                            ui,
                            "LOW-OVERHEAD UI DURING RENDER",
                            "Cap UI refresh to ~15 FPS during separation to keep CPU/GPU on audio",
                            &mut self.settings.throttle_ui_during_render,
                        ) {
                            changed = true;
                        }

                        if changed {
                            self.settings.apply_runtime();
                            self.settings.save();
                        }

                        ui.add_space(6.0);

                        // ---------------- FOOTER BAR ----------------
                        ui.horizontal(|ui| {
                            if fui_button(
                                ui,
                                "RESET DEFAULTS",
                                132.0,
                                28.0,
                                false,
                                FuiColors::CRIMSON_DIM,
                            )
                            .clicked()
                            {
                                let prev_gui_cpu = self.settings.gui_cpu_renderer;
                                self.settings = AppSettings::default();
                                self.settings.apply_runtime();
                                self.settings.save();
                                if prev_gui_cpu != self.settings.gui_cpu_renderer {
                                    self.settings_restart_needed = true;
                                }
                                self.push_log("SETTINGS RESET TO DEFAULTS");
                            }

                            if self.settings_restart_needed {
                                ui.add_space(10.0);
                                ui.label(
                                    RichText::new("RESTART TO APPLY GUI RENDERER")
                                        .font(font_bold(11.0))
                                        .color(FuiColors::CRIMSON_GLOW),
                                );
                            }

                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if fui_button(
                                        ui,
                                        "CLOSE",
                                        92.0,
                                        28.0,
                                        true,
                                        FuiColors::CRIMSON,
                                    )
                                    .clicked()
                                    {
                                        open = false;
                                    }
                                },
                            );
                        });
                    });

                // Crisp crimson corner L-brackets around modal frame
                let r = ui.min_rect();
                let p = ui.painter();
                let len = 8.0;
                let st = Stroke::new(1.5, FuiColors::CRIMSON);
                p.line_segment([r.left_top(), pos2(r.left() + len, r.top())], st);
                p.line_segment([r.left_top(), pos2(r.left(), r.top() + len)], st);
                p.line_segment([r.right_top(), pos2(r.right() - len, r.top())], st);
                p.line_segment([r.right_top(), pos2(r.right(), r.top() + len)], st);
                p.line_segment([r.left_bottom(), pos2(r.left() + len, r.bottom())], st);
                p.line_segment([r.left_bottom(), pos2(r.left(), r.bottom() - len)], st);
                p.line_segment([r.right_bottom(), pos2(r.right() - len, r.bottom())], st);
                p.line_segment([r.right_bottom(), pos2(r.right(), r.bottom() - len)], st);
            });
        self.show_settings = open;
    }
}

impl eframe::App for DeformatorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        self.poll_worker();
        self.handle_file_drops(&ctx);

        // Spacebar toggles Play / Pause cleanly (and consumes the key so no focused button double-fires)
        if self.input_audio.is_some()
            && !ctx.egui_wants_keyboard_input()
            && ctx.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Space))
        {
            let playing = self.player.is_playing();
            self.player.set_playing(!playing);
        }

        // Sync genuine real-time DSP visualizers to live playhead / separation window
        self.update_live_analysis();

        if self.is_separating
            || self.is_decoding
            || self.downloading_model.is_some()
            || self.player.is_playing()
        {
            let interval_ms = if self.is_separating && self.settings.throttle_ui_during_render {
                66
            } else {
                33
            };
            ctx.request_repaint_after(Duration::from_millis(interval_ms));
        }

        if self.show_settings && ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
            self.show_settings = false;
        }

        egui::CentralPanel::default()
            .frame(
                egui::Frame::NONE
                    .fill(FuiColors::VOID)
                    .inner_margin(egui::Margin::same(12)),
            )
            .show(ui, |ui| {
                self.draw_unified_workspace(ui);
            });

        if self.show_settings {
            self.draw_settings_modal(&ctx);
        }
    }
}

fn compute_waveform(buf: &AudioBuffer, n_bins: usize) -> WaveformData {
    let n = buf.num_frames();
    if n == 0 || n_bins == 0 {
        return WaveformData::default();
    }
    let ch0 = &buf.channels[0];
    let ch1 = buf.channels.get(1).unwrap_or(ch0);
    let sr = (buf.sample_rate as f32).max(8000.0);
    let step = (n as f64 / n_bins as f64).max(1.0);

    // Lightweight 1-pole crossover filters (250 Hz low/mid, 3500 Hz mid/high) for 3-band spectral strip
    let a_low = 1.0 - (-2.0 * std::f32::consts::PI * 250.0 / sr).exp();
    let a_mid = 1.0 - (-2.0 * std::f32::consts::PI * 3500.0 / sr).exp();
    let mut lp_low = 0.0f32;
    let mut lp_mid = 0.0f32;

    let mut pos_peaks = Vec::with_capacity(n_bins);
    let mut neg_peaks = Vec::with_capacity(n_bins);
    let mut peaks = Vec::with_capacity(n_bins);
    let mut rms = Vec::with_capacity(n_bins);
    let mut band_low = Vec::with_capacity(n_bins);
    let mut band_mid = Vec::with_capacity(n_bins);
    let mut band_high = Vec::with_capacity(n_bins);

    let mut max_lo = 1e-6f32;
    let mut max_md = 1e-6f32;
    let mut max_hi = 1e-6f32;

    for b in 0..n_bins {
        let s = (b as f64 * step) as usize;
        let e = (((b + 1) as f64 * step) as usize).min(n).max(s + 1);
        let end = e.min(n);
        let mut p_pos = 0.0f32;
        let mut p_neg = 0.0f32;
        let mut sq = 0.0f64;
        let mut lo_sq = 0.0f64;
        let mut md_sq = 0.0f64;
        let mut hi_sq = 0.0f64;
        let mut cnt = 0usize;
        for i in s..end {
            let l = ch0[i];
            let r = ch1[i];
            let s_max = l.max(r);
            let s_min = l.min(r);
            if s_max > p_pos {
                p_pos = s_max;
            }
            if -s_min > p_neg {
                p_neg = -s_min;
            }
            let m = 0.5 * (l + r);
            sq += (l as f64 * l as f64 + r as f64 * r as f64) * 0.5;

            lp_low += a_low * (m - lp_low);
            lp_mid += a_mid * (m - lp_mid);
            let lo = lp_low;
            let md = lp_mid - lp_low;
            let hi = m - lp_mid;
            lo_sq += (lo as f64) * (lo as f64);
            md_sq += (md as f64) * (md as f64);
            hi_sq += (hi as f64) * (hi as f64);
            cnt += 1;
        }
        let inv = if cnt > 0 { 1.0 / cnt as f64 } else { 0.0 };
        let lo_e = (lo_sq * inv).sqrt() as f32;
        let md_e = (md_sq * inv).sqrt() as f32;
        let hi_e = (hi_sq * inv).sqrt() as f32;
        max_lo = max_lo.max(lo_e);
        max_md = max_md.max(md_e);
        max_hi = max_hi.max(hi_e);

        pos_peaks.push(p_pos);
        neg_peaks.push(p_neg);
        peaks.push(p_pos.max(p_neg));
        rms.push((sq * inv).sqrt() as f32);
        band_low.push(lo_e);
        band_mid.push(md_e);
        band_high.push(hi_e);
    }

    // Normalize 3-band spectral strip cleanly per band
    for v in &mut band_low {
        *v = (*v / max_lo).clamp(0.0, 1.0);
    }
    for v in &mut band_mid {
        *v = (*v / max_md).clamp(0.0, 1.0);
    }
    for v in &mut band_high {
        *v = (*v / max_hi).clamp(0.0, 1.0);
    }

    WaveformData {
        pos_peaks,
        neg_peaks,
        peaks,
        rms,
        band_low,
        band_mid,
        band_high,
    }
}

/// Compute 100% authentic DSP telemetry from the actual PCM audio at `frame_idx`:
/// - Zero-crossing triggered stereo PCM oscilloscope (`scope_l`, `scope_r`)
/// - Calibrated 4096-pt Hann FFT spectrum (`-72..0 dBFS`, log-spaced 20Hz..20kHz, never clips loud masters)
/// - Exact DeFormer 3-band Parseval RMS (`LOW: 1..359`, `MID: 359..1163`, `HI: 1163..2049`)
/// - Stereo M/S goniometer cloud + true Pearson L/R correlation coefficient
fn compute_live_frame_analysis(
    fft: &DeFormerStft,
    buf: &AudioBuffer,
    frame_idx: usize,
) -> LiveFrameAnalysis {
    let n = buf.num_frames();
    if n == 0 {
        return LiveFrameAnalysis::default();
    }
    let ch0 = &buf.channels[0];
    let ch1 = buf.channels.get(1).unwrap_or(ch0);
    let sr = (buf.sample_rate as f32).max(8000.0);

    // 1. Real zero-crossing triggered stereo oscilloscope window (512 samples ~ 11.6 ms @ 44.1 kHz)
    let search_start = frame_idx.min(n.saturating_sub(1));
    let search_end = (search_start + 256).min(n.saturating_sub(1));
    let mut trig = search_start;
    for i in search_start..search_end {
        if ch0[i] <= 0.0 && ch0[i + 1] > 0.0 {
            trig = i;
            break;
        }
    }
    let scope_len = 512usize;
    let scope_pts = 160usize;
    let mut scope_l = Vec::with_capacity(scope_pts);
    let mut scope_r = Vec::with_capacity(scope_pts);
    let mut win_peak = 0.0f32;
    for p in 0..scope_pts {
        let idx = (trig + (p * scope_len) / scope_pts).min(n - 1);
        let l = ch0[idx];
        let r = ch1[idx];
        win_peak = win_peak.max(l.abs()).max(r.abs());
        scope_l.push(l);
        scope_r.push(r);
    }

    // 2. Real stereo M/S goniometer + exact Pearson L/R phase correlation over 1024 samples
    let gonio_window = 1024usize.min(n.saturating_sub(search_start));
    let gonio_pts = 160usize;
    let mut goniometer = Vec::with_capacity(gonio_pts);
    let mut sum_lr = 0.0f64;
    let mut sum_ll = 0.0f64;
    let mut sum_rr = 0.0f64;
    let step_g = (gonio_window / gonio_pts).max(1);
    for i in 0..gonio_window {
        let l = ch0[search_start + i];
        let r = ch1[search_start + i];
        sum_lr += l as f64 * r as f64;
        sum_ll += l as f64 * l as f64;
        sum_rr += r as f64 * r as f64;
        if i % step_g == 0 && goniometer.len() < gonio_pts {
            let s = (l - r) * 0.707_106_77;
            let m = (l + r) * 0.707_106_77;
            goniometer.push((s, m));
        }
    }
    let denom = (sum_ll * sum_rr).sqrt();
    let has_signal = denom > 1e-8;
    let correlation = if has_signal {
        (sum_lr / denom).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    };

    // 3. Real 4096-pt calibrated Hann FFT on actual mono samples centered near `frame_idx`
    let nfft = fft.nfft;
    let fft_start = search_start.saturating_sub(nfft / 4);
    let fft_end = (fft_start + nfft).min(n);
    let mut mono = vec![0.0f32; nfft];
    for (dst, i) in mono.iter_mut().zip(fft_start..fft_end) {
        *dst = 0.5 * (ch0[i] + ch1[i]);
    }
    let mags = fft.hann_magnitude_spectrum(&mono);
    let n_freq = mags.len(); // 2049 for nfft=4096

    // Map 2049 linear FFT bins -> 64 log-spaced points (20 Hz .. 20 kHz) calibrated [-72..0 dBFS]
    let n_spec = 64usize;
    let mut spectrum64 = vec![0.0f32; n_spec];
    let f_min = 20.0f32;
    let f_max = (sr * 0.5).min(20000.0).max(1000.0);
    let hz_per_bin = sr / nfft as f32;
    for b in 0..n_spec {
        let u0 = b as f32 / n_spec as f32;
        let u1 = (b + 1) as f32 / n_spec as f32;
        let hz0 = f_min * (f_max / f_min).powf(u0);
        let hz1 = f_min * (f_max / f_min).powf(u1);
        let k0 = ((hz0 / hz_per_bin).floor() as usize).clamp(1, n_freq - 1);
        let k1 = ((hz1 / hz_per_bin).ceil() as usize).clamp(k0 + 1, n_freq);
        // Peak-hold inside narrow log band (matches real FabFilter / DAW analyzers)
        let mut pk = 0.0f32;
        for &m in &mags[k0..k1] {
            if m > pk {
                pk = m;
            }
        }
        let db = 20.0 * pk.max(1e-5).log10();
        spectrum64[b] = ((db + 72.0) / 72.0).clamp(0.0, 1.0);
    }

    // 4. Exact DeFormer 3-band Parseval RMS on true [1..359], [359..1163], [1163..2049] bin splits!
    let split_ranges = [(1usize, 359usize), (359, 1163), (1163, n_freq)];
    let mut band_levels = [0.0f32; 3];
    let mut band_db = [-72.0f32; 3];
    for (bi, &(lo, hi)) in split_ranges.iter().enumerate() {
        let lo = lo.min(n_freq);
        let hi = hi.min(n_freq);
        let mut pow = 0.0f64;
        for &m in &mags[lo..hi] {
            pow += (m as f64) * (m as f64);
        }
        // Exact Parseval conversion for Hann single-sided magnitude: rms = sqrt((1/3) * sum(mag^2))
        let rms_band = ((pow / 3.0).sqrt() as f32).max(1e-5);
        let db = (20.0 * rms_band.log10()).clamp(-72.0, 0.0);
        band_db[bi] = db;
        band_levels[bi] = ((db + 60.0) / 60.0).clamp(0.0, 1.0);
    }

    LiveFrameAnalysis {
        scope_l,
        scope_r,
        window_peak: win_peak,
        spectrum64,
        band_levels,
        band_db,
        goniometer,
        correlation,
        has_signal,
    }
}
