//! Pure-Rust safe PyTorch `.pt` checkpoint reader for Meta's DeFormer.

pub mod config;
pub mod pickle;

use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use half::{bf16, f16};
use sha2::{Digest, Sha256};
use thiserror::Error;
use zip::ZipArchive;

pub use config::{
    BandSpec, DeFormerConfig, SLOT_NAMES, band_padding, band_sizes, downsampled_size,
    pick_num_heads,
};
pub use pickle::{PickleValue, StorageDType, TensorDesc};

pub const SUPPORTED_FORMAT_VERSION: i64 = 1;

#[derive(Debug, Error)]
pub enum PtError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("ZIP archive error: {0}")]
    Zip(#[from] zip::result::ZipError),
    #[error("Pickle parse error: {0}")]
    Pickle(String),
    #[error("Refused unsafe pickle callable: {0}")]
    UnsafeCallable(String),
    #[error("Invalid checkpoint structure: {0}")]
    InvalidFormat(String),
    #[error("Missing tensor '{0}' in checkpoint")]
    MissingTensor(String),
    #[error("SHA-256 mismatch: expected {expected}, got {actual}")]
    ChecksumMismatch { expected: String, actual: String },
}

/// A parsed DeFormer `.pt` checkpoint handle.
/// Holds the parsed config and tensor descriptors; tensor data is read on demand from the ZIP file.
pub struct DeFormerCheckpoint {
    pub format_version: i64,
    pub config: DeFormerConfig,
    pub tensors: HashMap<String, TensorDesc>,
    archive: ZipArchive<BufReader<File>>,
    prefix: String,
    storage_refcounts: HashMap<String, usize>,
    storage_cache: HashMap<String, Vec<u8>>,
}

impl DeFormerCheckpoint {
    /// Open and parse a PyTorch `.pt` DeFormer checkpoint without Python.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, PtError> {
        let file = File::open(path.as_ref())?;
        let mut archive = ZipArchive::new(BufReader::new(file))?;

        // Locate `<prefix>/data.pkl` (or `data.pkl`).
        let pkl_name = (0..archive.len())
            .filter_map(|i| {
                archive.by_index(i).ok().and_then(|e| {
                    let name = e.name().to_string();
                    if name == "data.pkl" || name.ends_with("/data.pkl") {
                        Some(name)
                    } else {
                        None
                    }
                })
            })
            .next()
            .ok_or_else(|| PtError::InvalidFormat("no data.pkl found inside .pt archive".into()))?;

        let prefix = pkl_name
            .strip_suffix("data.pkl")
            .unwrap_or("")
            .to_string();

        let mut pkl_bytes = Vec::new();
        archive.by_name(&pkl_name)?.read_to_end(&mut pkl_bytes)?;

        let root = pickle::parse_pickle(&pkl_bytes)?;

        let format_version = root
            .dict_get("format_version")
            .and_then(|v| v.as_i64())
            .unwrap_or(1);
        if format_version > SUPPORTED_FORMAT_VERSION {
            return Err(PtError::InvalidFormat(format!(
                "checkpoint format_version {format_version} is newer than supported {SUPPORTED_FORMAT_VERSION}"
            )));
        }

        let cfg_val = root
            .dict_get("config")
            .ok_or_else(|| PtError::InvalidFormat("missing 'config' dict".into()))?;
        let config = parse_config(cfg_val)?;

        let model_val = root
            .dict_get("model")
            .ok_or_else(|| PtError::InvalidFormat("missing 'model' state_dict".into()))?;
        let mut tensors = HashMap::new();
        if let PickleValue::Dict(pairs) = model_val {
            for (k, v) in pairs {
                if let (Some(name), PickleValue::Tensor(desc)) = (k.as_str(), v) {
                    tensors.insert(name.to_string(), desc.clone());
                }
            }
        } else {
            return Err(PtError::InvalidFormat("'model' entry is not a dict".into()));
        }

        let mut storage_refcounts: HashMap<String, usize> = HashMap::new();
        for desc in tensors.values() {
            *storage_refcounts.entry(desc.storage.key.clone()).or_insert(0) += 1;
        }

        Ok(Self {
            format_version,
            config,
            tensors,
            archive,
            prefix,
            storage_refcounts,
            storage_cache: HashMap::new(),
        })
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.tensors.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }

    pub fn tensor_desc(&self, name: &str) -> Result<&TensorDesc, PtError> {
        self.tensors
            .get(name)
            .ok_or_else(|| PtError::MissingTensor(name.to_string()))
    }

    /// Read a tensor as contiguous `Vec<f32>` in row-major order, along with its shape.
    /// Streams unshared storages directly and drops their raw ZIP bytes immediately to save RAM.
    pub fn read_tensor_f32(&mut self, name: &str) -> Result<(Vec<f32>, Vec<usize>), PtError> {
        let desc = self.tensor_desc(name)?.clone();
        let entry_path = format!("{}data/{}", self.prefix, desc.storage.key);
        let shared = self
            .storage_refcounts
            .get(&desc.storage.key)
            .copied()
            .unwrap_or(1)
            > 1;

        let local_raw: Vec<u8>;
        let raw: &[u8] = if shared {
            if !self.storage_cache.contains_key(&desc.storage.key) {
                let mut buf = Vec::new();
                self.archive.by_name(&entry_path)?.read_to_end(&mut buf)?;
                self.storage_cache.insert(desc.storage.key.clone(), buf);
            }
            self.storage_cache.get(&desc.storage.key).unwrap().as_slice()
        } else {
            let mut buf = Vec::new();
            self.archive.by_name(&entry_path)?.read_to_end(&mut buf)?;
            local_raw = buf;
            local_raw.as_slice()
        };

        let elem_size = desc.storage.dtype.elem_size();
        let numel: usize = desc.shape.iter().product();

        let is_contiguous = is_row_major_contiguous(&desc.shape, &desc.strides);
        let mut out = Vec::with_capacity(numel);

        if is_contiguous {
            let start_byte = desc.storage_offset * elem_size;
            let end_byte = start_byte + numel * elem_size;
            if end_byte > raw.len() {
                return Err(PtError::InvalidFormat(format!(
                    "tensor '{name}' exceeds storage '{}' ({end_byte} > {})",
                    desc.storage.key,
                    raw.len()
                )));
            }
            decode_slice_to_f32(&raw[start_byte..end_byte], desc.storage.dtype, &mut out)?;
        } else {
            let mut idx = vec![0usize; desc.shape.len()];
            for _ in 0..numel {
                let mut elem_off = desc.storage_offset;
                for (d, &i) in idx.iter().enumerate() {
                    elem_off += i * desc.strides[d];
                }
                let b_off = elem_off * elem_size;
                if b_off + elem_size > raw.len() {
                    return Err(PtError::InvalidFormat(format!(
                        "strided read OOB for tensor '{name}'"
                    )));
                }
                out.push(decode_one_f32(&raw[b_off..b_off + elem_size], desc.storage.dtype)?);

                for d in (0..desc.shape.len()).rev() {
                    idx[d] += 1;
                    if idx[d] < desc.shape[d] {
                        break;
                    }
                    idx[d] = 0;
                }
            }
        }

        if shared {
            if let Some(rc) = self.storage_refcounts.get_mut(&desc.storage.key) {
                *rc = rc.saturating_sub(1);
                if *rc == 0 {
                    self.storage_cache.remove(&desc.storage.key);
                }
            }
        }
        Ok((out, desc.shape))
    }

    /// Free cached raw storage buffers after all tensors have been transferred to device.
    pub fn clear_cache(&mut self) {
        self.storage_cache.clear();
    }
}

/// Compute lowercase hex SHA-256 of a file on disk.
pub fn sha256_file(path: impl AsRef<Path>) -> Result<String, PtError> {
    let mut file = File::open(path.as_ref())?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1024 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

pub fn verify_sha256(path: impl AsRef<Path>, expected_hex: &str) -> Result<(), PtError> {
    let actual = sha256_file(path)?;
    if actual.eq_ignore_ascii_case(expected_hex) {
        Ok(())
    } else {
        Err(PtError::ChecksumMismatch {
            expected: expected_hex.to_lowercase(),
            actual,
        })
    }
}

fn is_row_major_contiguous(shape: &[usize], strides: &[usize]) -> bool {
    if shape.len() != strides.len() {
        return false;
    }
    let mut expected = 1usize;
    for (&dim, &stride) in shape.iter().rev().zip(strides.iter().rev()) {
        if dim > 1 && stride != expected {
            return false;
        }
        expected = expected.saturating_mul(dim);
    }
    true
}

fn decode_one_f32(b: &[u8], dtype: StorageDType) -> Result<f32, PtError> {
    Ok(match dtype {
        StorageDType::F32 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
        StorageDType::F16 => f16::from_le_bytes([b[0], b[1]]).to_f32(),
        StorageDType::BF16 => bf16::from_le_bytes([b[0], b[1]]).to_f32(),
        StorageDType::F64 => {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
        }
        StorageDType::I64 => {
            i64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]) as f32
        }
        StorageDType::I32 => i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32,
        StorageDType::I16 => i16::from_le_bytes([b[0], b[1]]) as f32,
        StorageDType::I8 => (b[0] as i8) as f32,
        StorageDType::U8 => b[0] as f32,
        StorageDType::Bool => {
            if b[0] != 0 {
                1.0
            } else {
                0.0
            }
        }
    })
}

fn decode_slice_to_f32(raw: &[u8], dtype: StorageDType, out: &mut Vec<f32>) -> Result<(), PtError> {
    match dtype {
        StorageDType::F32 => {
            for chunk in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
        }
        StorageDType::F16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
        }
        StorageDType::BF16 => {
            for chunk in raw.chunks_exact(2) {
                out.push(bf16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
        }
        _ => {
            let es = dtype.elem_size();
            for chunk in raw.chunks_exact(es) {
                out.push(decode_one_f32(chunk, dtype)?);
            }
        }
    }
    Ok(())
}

fn parse_config(val: &PickleValue) -> Result<DeFormerConfig, PtError> {
    let default = DeFormerConfig::default();
    let get_usize = |k: &str, fb: usize| {
        val.dict_get(k)
            .and_then(|v| v.as_i64())
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(fb)
    };
    let get_f64 = |k: &str, fb: f64| val.dict_get(k).and_then(|v| v.as_f64()).unwrap_or(fb);

    Ok(DeFormerConfig {
        sources: val
            .dict_get("sources")
            .and_then(|v| v.as_string_seq())
            .unwrap_or(default.sources),
        sample_rate: get_usize("sample_rate", default.sample_rate),
        audio_channels: get_usize("audio_channels", default.audio_channels),
        segment_samples: get_usize("segment_samples", default.segment_samples),
        dims: val
            .dict_get("dims")
            .and_then(|v| v.as_usize_seq())
            .unwrap_or(default.dims),
        nfft: get_usize("nfft", default.nfft),
        hop_size: get_usize("hop_size", default.hop_size),
        band_ratios: val
            .dict_get("band_ratios")
            .and_then(|v| v.as_f64_seq())
            .unwrap_or(default.band_ratios),
        band_strides: val
            .dict_get("band_strides")
            .and_then(|v| v.as_usize_seq())
            .unwrap_or(default.band_strides),
        band_kernels: val
            .dict_get("band_kernels")
            .and_then(|v| v.as_usize_seq())
            .unwrap_or(default.band_kernels),
        band_depths: val
            .dict_get("band_depths")
            .and_then(|v| v.as_usize_seq())
            .unwrap_or(default.band_depths),
        band_compress: val
            .dict_get("band_compress")
            .and_then(|v| v.as_f64_seq())
            .unwrap_or(default.band_compress),
        conv_kernel: get_usize("conv_kernel", default.conv_kernel),
        slot_width: get_usize("slot_width", default.slot_width),
        n_demix_layers: get_usize("n_demix_layers", default.n_demix_layers),
        mlp_ratio: get_f64("mlp_ratio", default.mlp_ratio),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_latent_shapes_match_official_deformer() {
        // DeFormer-S: dims=[4, 256, 512] -> Fr=186, T=174
        let cfg_s = DeFormerConfig::default();
        assert_eq!(cfg_s.stft_padding(), 752);
        assert_eq!(cfg_s.latent_shape(), (186, 174));

        // DeFormer-paper: dims=[4, 240, 480, 960] -> Fr=57, T=174
        let cfg_paper = DeFormerConfig {
            dims: vec![4, 240, 480, 960],
            slot_width: 896,
            ..Default::default()
        };
        assert_eq!(cfg_paper.latent_shape(), (57, 174));

        // Head picking matches Python pick_num_heads
        assert_eq!(pick_num_heads(256, 64), 4);
        assert_eq!(pick_num_heads(512, 64), 8);
        assert_eq!(pick_num_heads(768, 64), 12);
        assert_eq!(pick_num_heads(896, 64), 14);
        assert_eq!(pick_num_heads(240, 64), 4);
        assert_eq!(pick_num_heads(480, 64), 8);
        assert_eq!(pick_num_heads(960, 64), 15);
    }
}
