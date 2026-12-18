use std::sync::atomic::{AtomicBool, AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{SampleFormat, Stream};
use deformator_audio::AudioBuffer;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlaybackSource {
    Input = 0,
    Stems = 1,
}

#[derive(Clone)]
pub struct StemMixControl {
    #[allow(dead_code)]
    pub name: String,
    pub gain: f32,
    pub mute: bool,
    pub solo: bool,
    pub peak: f32,
}

struct SharedPlayback {
    input_audio: Option<AudioBuffer>,
    input_frames: usize,
    input_peak: f32,

    stems: Vec<AudioBuffer>,
    stems_frames: usize,
    controls: Vec<StemMixControl>,
    sample_rate: u32,
}

/// Real-time audio engine powered by `cpal` supporting BOTH:
/// - Pre-separation source preview playback (click waveform to seek, play/stop/loop)
/// - Synchronized 12-stem live audition mixer (Solo / Mute / Gain / live peak meters)
pub struct StemPlayer {
    shared: Arc<Mutex<SharedPlayback>>,
    playing: Arc<AtomicBool>,
    looping: Arc<AtomicBool>,
    source_mode: Arc<AtomicU8>,
    pos_frames: Arc<AtomicUsize>,
    _stream: Option<Stream>,
    pub output_sr: u32,
}

impl StemPlayer {
    pub fn new() -> Self {
        let shared = Arc::new(Mutex::new(SharedPlayback {
            input_audio: None,
            input_frames: 0,
            input_peak: 0.0,
            stems: Vec::new(),
            stems_frames: 0,
            controls: Vec::new(),
            sample_rate: 44100,
        }));
        let playing = Arc::new(AtomicBool::new(false));
        let looping = Arc::new(AtomicBool::new(false));
        let source_mode = Arc::new(AtomicU8::new(PlaybackSource::Input as u8));
        let pos_frames = Arc::new(AtomicUsize::new(0));

        let (stream, output_sr) = Self::init_stream(
            Arc::clone(&shared),
            Arc::clone(&playing),
            Arc::clone(&looping),
            Arc::clone(&source_mode),
            Arc::clone(&pos_frames),
        );

        Self {
            shared,
            playing,
            looping,
            source_mode,
            pos_frames,
            _stream: stream,
            output_sr,
        }
    }

    fn init_stream(
        shared: Arc<Mutex<SharedPlayback>>,
        playing: Arc<AtomicBool>,
        looping: Arc<AtomicBool>,
        source_mode: Arc<AtomicU8>,
        pos_frames: Arc<AtomicUsize>,
    ) -> (Option<Stream>, u32) {
        let host = cpal::default_host();
        let Some(device) = host.default_output_device() else {
            return (None, 44100);
        };
        let Ok(config) = device.default_output_config() else {
            return (None, 44100);
        };
        let out_sr = config.sample_rate();
        let out_ch = config.channels() as usize;
        let sample_format = config.sample_format();
        let stream_cfg = config.into();

        let err_fn = |err| tracing::warn!("cpal output stream error: {err}");

        let stream_res = match sample_format {
            SampleFormat::F32 => device.build_output_stream(
                stream_cfg,
                move |data: &mut [f32], _| {
                    fill_f32(
                        data,
                        out_ch,
                        &shared,
                        &playing,
                        &looping,
                        &source_mode,
                        &pos_frames,
                    );
                },
                err_fn,
                None,
            ),
            SampleFormat::I16 => device.build_output_stream(
                stream_cfg,
                move |data: &mut [i16], _| {
                    let mut tmp = vec![0.0f32; data.len()];
                    fill_f32(
                        &mut tmp,
                        out_ch,
                        &shared,
                        &playing,
                        &looping,
                        &source_mode,
                        &pos_frames,
                    );
                    for (dst, &s) in data.iter_mut().zip(tmp.iter()) {
                        *dst = (s.clamp(-1.0, 1.0) * i16::MAX as f32) as i16;
                    }
                },
                err_fn,
                None,
            ),
            SampleFormat::U16 => device.build_output_stream(
                stream_cfg,
                move |data: &mut [u16], _| {
                    let mut tmp = vec![0.0f32; data.len()];
                    fill_f32(
                        &mut tmp,
                        out_ch,
                        &shared,
                        &playing,
                        &looping,
                        &source_mode,
                        &pos_frames,
                    );
                    for (dst, &s) in data.iter_mut().zip(tmp.iter()) {
                        *dst = ((s.clamp(-1.0, 1.0) * 0.5 + 0.5) * u16::MAX as f32) as u16;
                    }
                },
                err_fn,
                None,
            ),
            _ => return (None, out_sr),
        };

        if let Ok(stream) = stream_res {
            let _ = stream.play();
            (Some(stream), out_sr)
        } else {
            (None, out_sr)
        }
    }

    /// Load source input audio for instant pre-separation auditioning.
    pub fn load_input(&self, buf: &AudioBuffer) {
        self.playing.store(false, Ordering::Relaxed);
        self.pos_frames.store(0, Ordering::Relaxed);
        self.source_mode
            .store(PlaybackSource::Input as u8, Ordering::Relaxed);
        let ready = if buf.sample_rate != self.output_sr {
            deformator_audio::resample(buf, self.output_sr).unwrap_or_else(|_| buf.clone())
        } else {
            buf.clone()
        };
        let frames = ready.num_frames();
        let mut guard = self.shared.lock().unwrap();
        guard.input_frames = frames;
        guard.input_audio = Some(ready);
        guard.input_peak = 0.0;
        guard.sample_rate = self.output_sr;
    }

    /// Load separated stems into the synchronized 12-channel mixer and switch playback to stems.
    pub fn load_stems(&self, stems: Vec<(String, AudioBuffer)>) {
        self.playing.store(false, Ordering::Relaxed);
        self.pos_frames.store(0, Ordering::Relaxed);
        self.source_mode
            .store(PlaybackSource::Stems as u8, Ordering::Relaxed);
        let mut guard = self.shared.lock().unwrap();
        let mut buffers = Vec::with_capacity(stems.len());
        let mut controls = Vec::with_capacity(stems.len());
        let mut max_frames = 0usize;

        for (name, buf) in stems {
            let ready = if buf.sample_rate != self.output_sr {
                deformator_audio::resample(&buf, self.output_sr).unwrap_or(buf)
            } else {
                buf
            };
            max_frames = max_frames.max(ready.num_frames());
            buffers.push(ready);
            controls.push(StemMixControl {
                name,
                gain: 1.0,
                mute: false,
                solo: false,
                peak: 0.0,
            });
        }
        guard.stems = buffers;
        guard.controls = controls;
        guard.stems_frames = max_frames;
        guard.sample_rate = self.output_sr;
    }

    pub fn source_mode(&self) -> PlaybackSource {
        if self.source_mode.load(Ordering::Relaxed) == PlaybackSource::Stems as u8 {
            PlaybackSource::Stems
        } else {
            PlaybackSource::Input
        }
    }

    pub fn set_source_mode(&self, mode: PlaybackSource) {
        let prev = self.source_mode();
        if prev != mode {
            let frac = self.progress_fraction();
            self.source_mode.store(mode as u8, Ordering::Relaxed);
            self.seek_fraction(frac);
        }
    }

    pub fn is_playing(&self) -> bool {
        self.playing.load(Ordering::Relaxed)
    }

    pub fn set_playing(&self, play: bool) {
        self.playing.store(play, Ordering::Relaxed);
    }

    pub fn set_looping(&self, lp: bool) {
        self.looping.store(lp, Ordering::Relaxed);
    }

    pub fn is_looping(&self) -> bool {
        self.looping.load(Ordering::Relaxed)
    }

    pub fn stop(&self) {
        self.playing.store(false, Ordering::Relaxed);
        self.pos_frames.store(0, Ordering::Relaxed);
    }

    pub fn active_frames(&self) -> usize {
        let guard = self.shared.lock().unwrap();
        match self.source_mode() {
            PlaybackSource::Input => guard.input_frames,
            PlaybackSource::Stems => guard.stems_frames,
        }
    }

    pub fn seek_fraction(&self, frac: f32) {
        let n = self.active_frames();
        let idx = ((frac.clamp(0.0, 1.0) * n as f32) as usize).min(n.saturating_sub(1));
        self.pos_frames.store(idx, Ordering::Relaxed);
    }

    pub fn progress_fraction(&self) -> f32 {
        let n = self.active_frames();
        if n == 0 {
            0.0
        } else {
            (self.pos_frames.load(Ordering::Relaxed) as f32 / n as f32).clamp(0.0, 1.0)
        }
    }

    pub fn current_secs(&self) -> f64 {
        self.pos_frames.load(Ordering::Relaxed) as f64 / self.output_sr.max(1) as f64
    }

    pub fn total_secs(&self) -> f64 {
        self.active_frames() as f64 / self.output_sr.max(1) as f64
    }

    pub fn snapshot_controls(&self) -> Vec<StemMixControl> {
        self.shared.lock().unwrap().controls.clone()
    }

    pub fn update_control(&self, idx: usize, gain: f32, mute: bool, solo: bool) {
        let mut guard = self.shared.lock().unwrap();
        if let Some(c) = guard.controls.get_mut(idx) {
            c.gain = gain;
            c.mute = mute;
            c.solo = solo;
        }
    }

    /// Render a custom stereo mixdown of all currently active stems with their current gain/solo/mute.
    pub fn render_mixdown(&self) -> Option<AudioBuffer> {
        let guard = self.shared.lock().unwrap();
        if guard.stems.is_empty() || guard.stems_frames == 0 {
            return None;
        }
        let any_solo = guard.controls.iter().any(|c| c.solo);
        let n = guard.stems_frames;
        let mut left = vec![0.0f32; n];
        let mut right = vec![0.0f32; n];

        for (stem, ctrl) in guard.stems.iter().zip(guard.controls.iter()) {
            let active = if any_solo { ctrl.solo } else { !ctrl.mute };
            if !active || ctrl.gain <= 1e-4 {
                continue;
            }
            let ch0 = &stem.channels[0];
            let ch1 = stem.channels.get(1).unwrap_or(ch0);
            let len = ch0.len().min(n);
            for i in 0..len {
                left[i] += ch0[i] * ctrl.gain;
                right[i] += ch1[i] * ctrl.gain;
            }
        }
        Some(AudioBuffer {
            channels: vec![left, right],
            sample_rate: guard.sample_rate,
        })
    }
}

fn fill_f32(
    out: &mut [f32],
    out_ch: usize,
    shared: &Arc<Mutex<SharedPlayback>>,
    playing: &Arc<AtomicBool>,
    looping: &Arc<AtomicBool>,
    source_mode: &Arc<AtomicU8>,
    pos_frames: &Arc<AtomicUsize>,
) {
    out.fill(0.0);
    if !playing.load(Ordering::Relaxed) {
        if let Ok(mut guard) = shared.try_lock() {
            guard.input_peak *= 0.82;
            for c in &mut guard.controls {
                c.peak *= 0.82;
            }
        }
        return;
    }
    let Ok(mut guard) = shared.try_lock() else {
        return;
    };

    let mode = source_mode.load(Ordering::Relaxed);
    let mut pos = pos_frames.load(Ordering::Relaxed);

    if mode == PlaybackSource::Input as u8 {
        let n_total = guard.input_frames;
        let Some(ref buf) = guard.input_audio else {
            return;
        };
        if n_total == 0 {
            return;
        }
        let ch0 = &buf.channels[0];
        let ch1 = buf.channels.get(1).unwrap_or(ch0);
        let mut pk = 0.0f32;
        for frame in out.chunks_mut(out_ch) {
            if pos >= n_total {
                if looping.load(Ordering::Relaxed) {
                    pos = 0;
                } else {
                    playing.store(false, Ordering::Relaxed);
                    break;
                }
            }
            let l = ch0.get(pos).copied().unwrap_or(0.0);
            let r = ch1.get(pos).copied().unwrap_or(l);
            pk = pk.max(l.abs().max(r.abs()));
            if out_ch >= 2 {
                frame[0] = l.clamp(-1.0, 1.0);
                frame[1] = r.clamp(-1.0, 1.0);
            } else if out_ch == 1 {
                frame[0] = ((l + r) * 0.5).clamp(-1.0, 1.0);
            }
            pos += 1;
        }
        guard.input_peak = guard.input_peak * 0.72 + pk * 0.28;
        pos_frames.store(pos, Ordering::Relaxed);
        return;
    }

    let n_total = guard.stems_frames;
    if n_total == 0 || guard.stems.is_empty() {
        return;
    }

    let any_solo = guard.controls.iter().any(|c| c.solo);
    let mut local_peaks = vec![0.0f32; guard.stems.len()];

    for frame in out.chunks_mut(out_ch) {
        if pos >= n_total {
            if looping.load(Ordering::Relaxed) {
                pos = 0;
            } else {
                playing.store(false, Ordering::Relaxed);
                break;
            }
        }

        let mut l = 0.0f32;
        let mut r = 0.0f32;
        for (idx, (stem, ctrl)) in guard.stems.iter().zip(guard.controls.iter()).enumerate() {
            let active = if any_solo { ctrl.solo } else { !ctrl.mute };
            if !active || ctrl.gain <= 1e-4 {
                continue;
            }
            let s_l = stem.channels[0].get(pos).copied().unwrap_or(0.0) * ctrl.gain;
            let s_r = stem
                .channels
                .get(1)
                .and_then(|c| c.get(pos))
                .copied()
                .unwrap_or(s_l)
                * ctrl.gain;
            l += s_l;
            r += s_r;
            let pk = s_l.abs().max(s_r.abs());
            if pk > local_peaks[idx] {
                local_peaks[idx] = pk;
            }
        }

        if out_ch >= 2 {
            frame[0] = l.clamp(-1.0, 1.0);
            frame[1] = r.clamp(-1.0, 1.0);
        } else if out_ch == 1 {
            frame[0] = ((l + r) * 0.5).clamp(-1.0, 1.0);
        }
        pos += 1;
    }

    for (ctrl, pk) in guard.controls.iter_mut().zip(local_peaks.into_iter()) {
        ctrl.peak = ctrl.peak * 0.72 + pk * 0.28;
    }
    pos_frames.store(pos, Ordering::Relaxed);
}
