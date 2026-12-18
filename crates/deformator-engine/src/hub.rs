use std::fs::{self, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use deformator_pt::verify_sha256;
use directories::{ProjectDirs, UserDirs};
use reqwest::header::{AUTHORIZATION, RANGE};

use crate::EngineError;

pub const HF_REPO_BASE: &str = "https://huggingface.co/facebook/DeFormer/resolve/main";

#[derive(Debug, Clone, Copy)]
pub struct ModelSpec {
    pub id: &'static str,
    pub display_name: &'static str,
    pub filename: &'static str,
    pub sha256: &'static str,
    pub approx_size_bytes: u64,
    pub params_millions: f32,
    pub csdr_all: f32,
    pub tflops_per_window: f32,
    pub description: &'static str,
}

/// Official Meta FAIR DeFormer v1.0.0 release checkpoints (CC-BY-NC 4.0).
pub const OFFICIAL_MODELS: &[ModelSpec] = &[
    ModelSpec {
        id: "deformer_s",
        display_name: "DeFormer-S (Fast / Recommended)",
        filename: "deformer_s.pt",
        sha256: "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718",
        approx_size_bytes: 184_163_829,
        params_millions: 46.0,
        csdr_all: 7.36,
        tflops_per_window: 51.3,
        description: "46M params, 184 MB. Best balance of speed, memory, and separation quality.",
    },
    ModelSpec {
        id: "deformer_m",
        display_name: "DeFormer-M (Highest Quality)",
        filename: "deformer_m.pt",
        sha256: "71e7349625f591af13ecfb2a6dee3411f80609be7066bb278826ef0952d6f7ae",
        approx_size_bytes: 610_100_000,
        params_millions: 152.5,
        csdr_all: 7.88,
        tflops_per_window: 167.9,
        description: "152.5M params, 610 MB. Highest cSDR quality; best suited for strong GPUs.",
    },
    ModelSpec {
        id: "deformer_paper_adv",
        display_name: "DeFormer Paper + Adv (Lowest FLOPs)",
        filename: "deformer_paper_adv.pt",
        sha256: "5e7c18ff9bf9c1b5e515fb752f804f79cd1b717744fa0323ab06a58f7609ae98",
        approx_size_bytes: 623_300_000,
        params_millions: 155.8,
        csdr_all: 6.96,
        tflops_per_window: 41.3,
        description: "155.8M params, 623 MB. 3-level encoder makes it ~20% fewer FLOPs than S.",
    },
    ModelSpec {
        id: "deformer_paper",
        display_name: "DeFormer Paper (Base)",
        filename: "deformer_paper.pt",
        sha256: "817259d48fdd71925e966dde29cfc5a0f018b7733fe054d60080de37d0ad8b81",
        approx_size_bytes: 623_300_000,
        params_millions: 155.8,
        csdr_all: 6.56,
        tflops_per_window: 41.3,
        description: "155.8M params, 623 MB. Supervised paper baseline without adversarial tuning.",
    },
];

pub fn find_model(id: &str) -> Option<&'static ModelSpec> {
    OFFICIAL_MODELS
        .iter()
        .find(|m| m.id.eq_ignore_ascii_case(id) || m.filename.eq_ignore_ascii_case(id))
}

/// Platform-native model cache directory:
/// - macOS: `~/Library/Application Support/Deformator/models`
/// - Windows: `%APPDATA%\Deformator\models`
/// - Linux: `~/.local/share/deformator/models`
pub fn default_models_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("DEFORMATOR_MODELS_DIR") {
        return PathBuf::from(custom);
    }
    if let Some(proj) = ProjectDirs::from("io", "deformator", "Deformator") {
        proj.data_dir().join("models")
    } else {
        PathBuf::from("models")
    }
}

/// Guaranteed writable default directory for separated stems (never relies on CWD,
/// which is read-only `/` when launched as a macOS `.app` bundle from Finder).
pub fn default_output_dir() -> PathBuf {
    if let Some(user) = UserDirs::new() {
        if let Some(audio) = user.audio_dir() {
            return audio.join("Deformator");
        }
        if let Some(desktop) = user.desktop_dir() {
            return desktop.join("Deformator");
        }
        return user.home_dir().join("Deformator");
    }
    std::env::temp_dir().join("Deformator")
}

pub fn model_path(models_dir: &Path, spec: &ModelSpec) -> PathBuf {
    models_dir.join(spec.filename)
}

pub fn is_model_installed(models_dir: &Path, spec: &ModelSpec) -> bool {
    let p = model_path(models_dir, spec);
    p.is_file() && fs::metadata(&p).map(|m| m.len() > 10_000_000).unwrap_or(false)
}

#[derive(Debug, Clone, Copy)]
pub struct DownloadProgress {
    pub downloaded_bytes: u64,
    pub total_bytes: u64,
}

/// Download an official DeFormer checkpoint from Hugging Face with HTTP Range resume,
/// optional Bearer token (in case Meta gates the repo), and strict SHA-256 verification.
pub fn download_model<F>(
    spec: &ModelSpec,
    models_dir: &Path,
    hf_token: Option<&str>,
    cancel: Option<&AtomicBool>,
    mut on_progress: F,
) -> Result<PathBuf, EngineError>
where
    F: FnMut(DownloadProgress),
{
    fs::create_dir_all(models_dir)?;
    let final_path = model_path(models_dir, spec);
    if final_path.is_file() {
        if verify_sha256(&final_path, spec.sha256).is_ok() {
            let sz = fs::metadata(&final_path)?.len();
            on_progress(DownloadProgress {
                downloaded_bytes: sz,
                total_bytes: sz,
            });
            return Ok(final_path);
        }
    }

    let part_path = models_dir.join(format!("{}.part", spec.filename));
    let mut existing = if part_path.is_file() {
        fs::metadata(&part_path)?.len()
    } else {
        0
    };

    let url = format!("{HF_REPO_BASE}/{}", spec.filename);
    let client = reqwest::blocking::Client::builder()
        .user_agent("Deformator/0.1")
        .build()
        .map_err(|e| EngineError::Download(e.to_string()))?;

    let mut req = client.get(&url);
    if let Some(tok) = hf_token.filter(|t| !t.trim().is_empty()) {
        req = req.header(AUTHORIZATION, format!("Bearer {}", tok.trim()));
    }
    if existing > 0 {
        req = req.header(RANGE, format!("bytes={existing}-"));
    }

    let mut resp = req
        .send()
        .map_err(|e| EngineError::Download(format!("HTTP request failed: {e}")))?;

    let status = resp.status();
    if status.as_u16() == 401 || status.as_u16() == 403 {
        return Err(EngineError::AuthRequired(
            "Hugging Face returned 401/403. Accept the license on https://huggingface.co/facebook/DeFormer and provide an HF token.".into(),
        ));
    }
    if status.as_u16() == 416 {
        // Partial file already complete or stale; restart cleanly.
        let _ = fs::remove_file(&part_path);
        existing = 0;
        let mut retry = client.get(&url);
        if let Some(tok) = hf_token.filter(|t| !t.trim().is_empty()) {
            retry = retry.header(AUTHORIZATION, format!("Bearer {}", tok.trim()));
        }
        resp = retry
            .send()
            .map_err(|e| EngineError::Download(format!("HTTP retry failed: {e}")))?;
    } else if !status.is_success() {
        return Err(EngineError::Download(format!(
            "unexpected HTTP status {status} for {url}"
        )));
    }

    let append = resp.status().as_u16() == 206 && existing > 0;
    if !append {
        existing = 0;
    }

    let content_len = resp.content_length().unwrap_or(0);
    let total_bytes = if content_len > 0 {
        existing + content_len
    } else {
        spec.approx_size_bytes
    };

    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .append(append)
        .truncate(!append)
        .open(&part_path)?;

    let mut downloaded = existing;
    on_progress(DownloadProgress {
        downloaded_bytes: downloaded,
        total_bytes,
    });

    let mut buf = vec![0u8; 256 * 1024];
    loop {
        if let Some(flag) = cancel {
            if flag.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }
        }
        let n = resp
            .read(&mut buf)
            .map_err(|e| EngineError::Download(format!("stream read error: {e}")))?;
        if n == 0 {
            break;
        }
        file.write_all(&buf[..n])?;
        downloaded += n as u64;
        on_progress(DownloadProgress {
            downloaded_bytes: downloaded,
            total_bytes,
        });
    }
    file.flush()?;
    drop(file);

    verify_sha256(&part_path, spec.sha256)?;
    fs::rename(&part_path, &final_path)?;
    Ok(final_path)
}
