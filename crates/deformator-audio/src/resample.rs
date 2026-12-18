use rubato::audioadapter::Adapter;
use rubato::audioadapter_buffers::direct::SequentialSliceOfVecs;
use rubato::{
    Async, Fft, FixedAsync, FixedSync, Resampler, SincInterpolationParameters,
    SincInterpolationType, WindowFunction,
};

use crate::{AudioBuffer, AudioError};

/// High-quality offline sample-rate conversion using Rubato (`Fft` synchronous resampler,
/// falling back to windowed sinc `Async` for exotic ratios).
pub fn resample(buf: &AudioBuffer, target_rate: u32) -> Result<AudioBuffer, AudioError> {
    if buf.sample_rate == target_rate || buf.num_frames() == 0 {
        return Ok(buf.clone());
    }

    let n_ch = buf.num_channels();
    let n_in = buf.num_frames();
    let input = SequentialSliceOfVecs::new(&buf.channels, n_ch, n_in)
        .map_err(|e| AudioError::Resample(format!("adapter init failed: {e}")))?;

    let interleaved = if let Ok(mut fft) = Fft::<f32>::new(
        buf.sample_rate as usize,
        target_rate as usize,
        1024,
        n_ch,
        FixedSync::Input,
    ) {
        fft.process_all(&input, n_in, None)
            .map_err(|e| AudioError::Resample(format!("fft resample failed: {e}")))?
    } else {
        let params = SincInterpolationParameters {
            sinc_len: 128,
            f_cutoff: Some(0.95),
            interpolation: SincInterpolationType::Cubic,
            oversampling_factor: 128,
            window: WindowFunction::BlackmanHarris2,
        };
        let ratio = target_rate as f64 / buf.sample_rate as f64;
        let mut sinc = Async::<f32>::new_sinc(ratio, 1.1, &params, 1024, n_ch, FixedAsync::Input)
            .map_err(|e| AudioError::Resample(format!("sinc init failed: {e}")))?;
        sinc.process_all(&input, n_in, None)
            .map_err(|e| AudioError::Resample(format!("sinc resample failed: {e}")))?
    };

    let n_out = interleaved.frames();
    let mut channels = vec![Vec::with_capacity(n_out); n_ch];
    for f in 0..n_out {
        for c in 0..n_ch {
            let v = interleaved.read_sample(c, f).unwrap_or(0.0);
            channels[c].push(v);
        }
    }

    Ok(AudioBuffer {
        channels,
        sample_rate: target_rate,
    })
}
