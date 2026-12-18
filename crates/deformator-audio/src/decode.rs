use std::fs::File;
use std::path::Path;
use std::process::{Command, Stdio};

use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::codecs::CodecParameters;
use symphonia::core::errors::Error as SymphError;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::FormatOptions;
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::{AudioBuffer, AudioError};

/// Decode any supported audio or video file into planar f32 samples `[channels][frames]`.
///
/// Primary path is 100% pure Rust (`symphonia`), supporting MP3, WAV, FLAC, OGG, M4A, AAC, ALAC,
/// AIFF, CAF, and video containers MP4/MOV/MKV/WebM (extracting the primary audio track).
/// If a format/codec is unsupported (e.g. AVI/WMV/AC3/DTS/Opus), falls back to a system-installed
/// `ffmpeg` binary on `PATH` if available (no bundled/downloaded sidecar).
pub fn decode_media(path: impl AsRef<Path>) -> Result<AudioBuffer, AudioError> {
    let path = path.as_ref();
    match decode_with_symphonia(path) {
        Ok(buf) => Ok(buf),
        Err(symph_err) => {
            if let Ok(buf) = decode_with_system_ffmpeg(path) {
                Ok(buf)
            } else {
                Err(symph_err)
            }
        }
    }
}

/// Pure-Rust decoding via Symphonia (handles audio files and MP4/MOV/MKV/WebM video containers).
pub fn decode_with_symphonia(path: &Path) -> Result<AudioBuffer, AudioError> {
    let file = File::open(path)?;
    let mss = MediaSourceStream::new(Box::new(file), Default::default());

    let mut hint = Hint::new();
    if let Some(ext) = path.extension().and_then(|e| e.to_str()) {
        hint.with_extension(ext);
    }

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            mss,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|e| AudioError::Decode(format!("symphonia probe failed: {e}")))?;

    // Find the first playable audio track (ignores video & subtitle tracks in MP4/MKV/WebM).
    let (track_id, audio_params) = format
        .tracks()
        .iter()
        .find_map(|t| match &t.codec_params {
            Some(CodecParameters::Audio(p)) => Some((t.id, p.clone())),
            _ => None,
        })
        .ok_or_else(|| AudioError::Decode("no audio track found in media file".into()))?;

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|e| AudioError::Decode(format!("unsupported audio codec: {e}")))?;

    let mut sample_rate = audio_params.sample_rate.unwrap_or(44100);
    let mut channels_out: Vec<Vec<f32>> = Vec::new();
    let mut packet_buf: Vec<Vec<f32>> = Vec::new();

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(SymphError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(SymphError::ResetRequired) => {
                decoder.reset();
                continue;
            }
            Err(e) => return Err(AudioError::Decode(format!("demux error: {e}"))),
        };

        if packet.track_id != track_id {
            continue;
        }

        match decoder.decode(&packet) {
            Ok(decoded) => {
                let spec = decoded.spec();
                sample_rate = spec.rate();
                let n_ch = spec.channels().count();
                if channels_out.is_empty() {
                    channels_out = vec![Vec::new(); n_ch];
                }
                packet_buf.clear();
                decoded.copy_to_vecs_planar::<f32>(&mut packet_buf);
                for (ch_dst, ch_src) in channels_out.iter_mut().zip(packet_buf.iter()) {
                    ch_dst.extend_from_slice(ch_src);
                }
            }
            Err(SymphError::DecodeError(_)) => {
                // Skip corrupted packet and continue decoding.
                continue;
            }
            Err(SymphError::IoError(e)) if e.kind() == std::io::ErrorKind::UnexpectedEof => break,
            Err(e) => return Err(AudioError::Decode(format!("decode error: {e}"))),
        }
    }

    if channels_out.is_empty() || channels_out[0].is_empty() {
        return Err(AudioError::Decode("decoded audio stream is empty".into()));
    }

    Ok(AudioBuffer {
        channels: channels_out,
        sample_rate,
    })
}

/// Optional fallback to system-installed `ffmpeg` (if present on PATH) for exotic codecs/containers.
fn decode_with_system_ffmpeg(path: &Path) -> Result<AudioBuffer, AudioError> {
    let target_sr = 44100u32;
    let output = Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args([
            "-vn",
            "-f",
            "f32le",
            "-acodec",
            "pcm_f32le",
            "-ac",
            "2",
            "-ar",
            "44100",
            "pipe:1",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| AudioError::Decode(format!("system ffmpeg unavailable: {e}")))?;

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(AudioError::Decode(format!("ffmpeg failed: {stderr}")));
    }

    let bytes = output.stdout;
    if bytes.len() < 8 {
        return Err(AudioError::Decode("ffmpeg produced empty audio".into()));
    }

    let n_frames = bytes.len() / 8;
    let mut left = Vec::with_capacity(n_frames);
    let mut right = Vec::with_capacity(n_frames);
    for frame in bytes.chunks_exact(8) {
        left.push(f32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]));
        right.push(f32::from_le_bytes([frame[4], frame[5], frame[6], frame[7]]));
    }

    Ok(AudioBuffer {
        channels: vec![left, right],
        sample_rate: target_sr,
    })
}

/// Convert arbitrary channel layout to stereo `[2][N]`:
/// - Mono is duplicated to stereo (matching `deformer/inference.py:134`).
/// - Stereo is kept as-is.
/// - Multi-channel (>2) is downmixed cleanly to stereo.
pub fn to_stereo(buf: &AudioBuffer) -> AudioBuffer {
    let n = buf.num_frames();
    let channels = match buf.channels.len() {
        0 => vec![vec![0.0; n], vec![0.0; n]],
        1 => vec![buf.channels[0].clone(), buf.channels[0].clone()],
        2 => buf.channels.clone(),
        ch_count => {
            // Standard downmix: keep L/R and fold center/surrounds with -3dB scaling.
            let mut l = buf.channels[0].clone();
            let mut r = buf.channels[1].clone();
            let scale = 1.0 / ((ch_count as f32) * 0.5).sqrt();
            for c in 2..ch_count {
                let src = &buf.channels[c];
                if c == 2 {
                    // Center channel -> both L and R
                    for i in 0..n {
                        l[i] += src[i] * 0.70710677;
                        r[i] += src[i] * 0.70710677;
                    }
                } else if c % 2 == 1 {
                    for i in 0..n {
                        l[i] += src[i] * scale;
                    }
                } else {
                    for i in 0..n {
                        r[i] += src[i] * scale;
                    }
                }
            }
            vec![l, r]
        }
    };
    AudioBuffer {
        channels,
        sample_rate: buf.sample_rate,
    }
}
