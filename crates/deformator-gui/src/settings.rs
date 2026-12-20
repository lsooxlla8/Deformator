use std::fs;
use std::path::PathBuf;

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct AppSettings {
    /// Enable custom fused CubeCL GPU kernels (`RMSNorm+FIS-RoPE`, `GroupNorm1+SiLU`).
    /// Takes effect immediately without restarting.
    pub fused_kernels: bool,
    /// Render the GUI on a CPU software adapter (D3D12 WARP on Windows, Mesa llvmpipe/lavapipe
    /// on Linux) to completely eliminate GPU contention with Vulkan/CUDA compute.
    /// Falls back gracefully to Integrated GPU on platforms without a software wgpu adapter (macOS).
    /// Takes effect on next app restart.
    pub gui_cpu_renderer: bool,
    /// Explicitly prefer `DiscreteGpu(0)` on Vulkan so hybrid laptops never pick Intel/AMD iGPU.
    pub prefer_discrete_gpu: bool,
    /// Cap GUI repaint rate during active neural rendering so CPU & GPU stay dedicated to audio.
    pub throttle_ui_during_render: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        Self {
            fused_kernels: true,
            gui_cpu_renderer: true,
            prefer_discrete_gpu: true,
            throttle_ui_during_render: true,
        }
    }
}

impl AppSettings {
    pub fn path() -> PathBuf {
        if let Some(proj) = directories::ProjectDirs::from("org", "deformator", "Deformator") {
            proj.config_dir().join("settings.json")
        } else {
            PathBuf::from("deformator_settings.json")
        }
    }

    pub fn load() -> Self {
        let path = Self::path();
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(parsed) = serde_json::from_str::<Self>(&raw) {
                return parsed;
            }
        }
        Self::default()
    }

    pub fn save(&self) {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = fs::write(&path, json);
        }
    }

    pub fn apply_runtime(&self) {
        deformator_engine::set_fused_kernels_enabled(self.fused_kernels);
        deformator_engine::set_prefer_discrete_gpu(self.prefer_discrete_gpu);
    }
}
