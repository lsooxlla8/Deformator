use std::fs;
use std::path::Path;

use flacenc::bitsink::ByteSink;
use flacenc::component::BitRepr;
use flacenc::error::Verify;

use crate::{AudioBuffer, AudioError};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputFormat {
    WavF32,
    WavPcm24,
    Flac24,
}

impl OutputFormat {
    pub fn extension(self) -> &'static str {
        match self {
            Self::WavF32 | Self::WavPcm24 => "wav",
            Self::Flac24 => "flac",
        }
    }
}

/// Write planar f32 audio buffer to disk in WAV (32-bit float or 24-bit PCM) or FLAC (24-bit).
pub fn write_audio(
    path: impl AsRef<Path>,
    buf: &AudioBuffer,
    format: OutputFormat,
) -> Result<(), AudioError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }

    match format {
        OutputFormat::WavF32 => write_wav_f32(path, buf),
        OutputFormat::WavPcm24 => write_wav_pcm24(path, buf),
        OutputFormat::Flac24 => write_flac_24(path, buf),
    }
}

fn write_wav_f32(path: &Path, buf: &AudioBuffer) -> Result<(), AudioError> {
    let spec = hound::WavSpec {
        channels: buf.num_channels() as u16,
        sample_rate: buf.sample_rate,
        bits_per_sample: 32,
        sample_format: hound::SampleFormat::Float,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| AudioError::Encode(format!("wav create failed: {e}")))?;
    let n = buf.num_frames();
    for i in 0..n {
        for ch in &buf.channels {
            writer
                .write_sample(ch[i])
                .map_err(|e| AudioError::Encode(format!("wav write failed: {e}")))?;
        }
    }
    writer
        .finalize()
        .map_err(|e| AudioError::Encode(format!("wav finalize failed: {e}")))?;
    Ok(())
}

fn write_wav_pcm24(path: &Path, buf: &AudioBuffer) -> Result<(), AudioError> {
    let spec = hound::WavSpec {
        channels: buf.num_channels() as u16,
        sample_rate: buf.sample_rate,
        bits_per_sample: 24,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer = hound::WavWriter::create(path, spec)
        .map_err(|e| AudioError::Encode(format!("wav create failed: {e}")))?;
    let n = buf.num_frames();
    for i in 0..n {
        for ch in &buf.channels {
            writer
                .write_sample(f32_to_pcm24(ch[i]))
                .map_err(|e| AudioError::Encode(format!("wav write failed: {e}")))?;
        }
    }
    writer
        .finalize()
        .map_err(|e| AudioError::Encode(format!("wav finalize failed: {e}")))?;
    Ok(())
}

fn write_flac_24(path: &Path, buf: &AudioBuffer) -> Result<(), AudioError> {
    let n_ch = buf.num_channels();
    let n = buf.num_frames();
    let mut interleaved = Vec::with_capacity(n * n_ch);
    for i in 0..n {
        for ch in &buf.channels {
            interleaved.push(f32_to_pcm24(ch[i]));
        }
    }

    let config = flacenc::config::Encoder::default()
        .into_verified()
        .map_err(|(_, e)| AudioError::Encode(format!("flac config error: {e}")))?;
    let source = flacenc::source::MemSource::from_samples(
        &interleaved,
        n_ch,
        24,
        buf.sample_rate as usize,
    );
    let mut stream = flacenc::encode_with_fixed_block_size(&config, source, config.block_size)
        .map_err(|e| AudioError::Encode(format!("flac encode error: {e}")))?;
    // RFC 9639: fixed-blocksize streams must declare min_block_size == max_block_size in StreamInfo
    // even when the final frame is shorter.
    stream
        .stream_info_mut()
        .set_block_sizes(config.block_size, config.block_size)
        .map_err(|e| AudioError::Encode(format!("flac streaminfo error: {e}")))?;

    let mut sink = ByteSink::new();
    stream
        .write(&mut sink)
        .map_err(|e| AudioError::Encode(format!("flac bitstream write error: {e}")))?;
    fs::write(path, sink.as_slice())?;
    Ok(())
}

#[inline]
fn f32_to_pcm24(x: f32) -> i32 {
    let clamped = x.clamp(-1.0, 1.0);
    let scaled = (clamped * 8_388_607.0).round() as i32;
    scaled.clamp(-8_388_608, 8_388_607)
}
