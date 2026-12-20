//! DeFormer neural source separation engine on Burn 0.22 + CubeCL.

pub mod blocks;
pub mod hub;
pub mod layers;
pub mod model;
#[cfg(target_os = "macos")]
pub mod mps;
pub mod separator;
pub mod sparse;
pub mod weights;

use burn::tensor::{DType, Device};
use thiserror::Error;

pub use hub::{
    DownloadProgress, ModelSpec, OFFICIAL_MODELS, default_models_dir, default_output_dir,
    download_model, find_model, is_model_installed, model_path,
};
pub use model::{DeFormerModel, RenderStage};
pub use separator::{SeparationProgress, SeparationResult, Separator};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Precision {
    F32,
    F16,
    BF16,
}

impl Precision {
    pub fn to_dtype(self) -> DType {
        match self {
            Self::F32 => DType::F32,
            Self::F16 => DType::F16,
            Self::BF16 => DType::BF16,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::F32 => "FP32 (Reference)",
            Self::F16 => "FP16 (Fast GPU)",
            Self::BF16 => "BF16 (Fast GPU)",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DevicePreference {
    Auto,
    Gpu,
    Cpu,
}

/// Resolve the best available Burn device according to user preference and compiled backends.
pub fn resolve_device(pref: DevicePreference) -> (Device, &'static str) {
    match pref {
        DevicePreference::Cpu => {
            #[cfg(feature = "flex")]
            {
                (Device::flex(), "CPU (Burn Flex)")
            }
            #[cfg(not(feature = "flex"))]
            {
                (Device::default(), "Default")
            }
        }
        DevicePreference::Auto | DevicePreference::Gpu => {
            #[cfg(feature = "cuda")]
            {
                return (Device::cuda(0), "NVIDIA CUDA");
            }
            #[cfg(all(not(feature = "cuda"), target_os = "macos"))]
            {
                return (Device::metal(Default::default()), "Apple MPSGraph (Metal)");
            }
            #[cfg(all(not(feature = "cuda"), not(target_os = "macos")))]
            {
                // Pin Vulkan SPIR-V so Windows & Linux unlock VK_KHR_cooperative_matrix
                // (Tensor Cores on NVIDIA RTX / AMD RDNA3+ / Intel Arc) instead of falling
                // back to slow WGSL-only DX12!
                return (
                    Device::vulkan(Default::default()),
                    "Vulkan SPIR-V (CubeCL)",
                );
            }
            #[allow(unreachable_code)]
            (Device::default(), "Default")
        }
    }
}

#[derive(Debug, Error)]
pub enum EngineError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Checkpoint error: {0}")]
    Pt(#[from] deformator_pt::PtError),
    #[error("Audio error: {0}")]
    Audio(#[from] deformator_audio::AudioError),
    #[error("Tensor shape mismatch for '{name}': expected {expected}, got {got:?}")]
    ShapeMismatch {
        name: String,
        expected: String,
        got: Vec<usize>,
    },
    #[error("Invalid input: {0}")]
    InvalidInput(String),
    #[error("Download error: {0}")]
    Download(String),
    #[error("Authentication required: {0}")]
    AuthRequired(String),
    #[error("Runtime error: {0}")]
    Runtime(String),
    #[error("Operation cancelled")]
    Cancelled,
}
