//! Pure-Rust audio/video decoding, resampling, PyTorch-exact STFT/iSTFT, and WAV/FLAC encoding.

pub mod decode;
pub mod encode;
pub mod resample;
pub mod stft;

use thiserror::Error;

pub use decode::{decode_media, decode_with_symphonia, to_stereo};
pub use encode::{OutputFormat, write_audio};
pub use resample::resample;
pub use stft::DeFormerStft;

#[derive(Debug, Error)]
pub enum AudioError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Media decode error: {0}")]
    Decode(String),
    #[error("Resample error: {0}")]
    Resample(String),
    #[error("Audio encode error: {0}")]
    Encode(String),
}

/// Planar float32 audio buffer `[channel][frame]`.
#[derive(Debug, Clone)]
pub struct AudioBuffer {
    pub channels: Vec<Vec<f32>>,
    pub sample_rate: u32,
}

impl AudioBuffer {
    pub fn num_channels(&self) -> usize {
        self.channels.len()
    }

    pub fn num_frames(&self) -> usize {
        self.channels.first().map_or(0, Vec::len)
    }

    pub fn duration_secs(&self) -> f64 {
        if self.sample_rate == 0 {
            0.0
        } else {
            self.num_frames() as f64 / self.sample_rate as f64
        }
    }

    /// Slice a `[start_frame .. end_frame]` sub-region cleanly.
    pub fn slice_frames(&self, start: usize, end: usize) -> Self {
        let len = self.num_frames();
        let s = start.min(len);
        let e = end.min(len).max(s);
        Self {
            channels: self.channels.iter().map(|c| c[s..e].to_vec()).collect(),
            sample_rate: self.sample_rate,
        }
    }

    /// Trim or zero-pad to an exact number of frames.
    pub fn resize_frames(&mut self, target_frames: usize) {
        for ch in &mut self.channels {
            ch.resize(target_frames, 0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_resample_and_wav_flac_roundtrip() {
        let sr = 48000u32;
        let len = 4800usize;
        let ch0: Vec<f32> = (0..len)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();
        let ch1: Vec<f32> = (0..len)
            .map(|i| (2.0 * std::f32::consts::PI * 880.0 * i as f32 / sr as f32).sin() * 0.5)
            .collect();
        let buf = AudioBuffer {
            channels: vec![ch0, ch1],
            sample_rate: sr,
        };

        let resampled = resample(&buf, 44100).expect("resample 48k->44.1k");
        assert_eq!(resampled.sample_rate, 44100);
        assert!((resampled.num_frames() as isize - 4410).abs() <= 4);

        let dir = std::env::temp_dir().join("deformator_audio_test");
        let wav_path = dir.join("test.wav");
        let flac_path = dir.join("test.flac");
        write_audio(&wav_path, &resampled, OutputFormat::WavF32).expect("write wav");
        write_audio(&flac_path, &resampled, OutputFormat::Flac24).expect("write flac");

        let decoded_wav = decode_with_symphonia(&wav_path).expect("decode wav");
        let decoded_flac = decode_with_symphonia(&flac_path).expect("decode flac");
        assert_eq!(decoded_wav.num_frames(), resampled.num_frames());
        assert_eq!(decoded_flac.num_frames(), resampled.num_frames());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
