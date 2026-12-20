#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio_player;
mod settings;
mod theme;
mod widgets;

use std::sync::{Arc, Mutex};

use eframe::egui;
use eframe::egui_wgpu::{WgpuConfiguration, WgpuSetup, WgpuSetupCreateNew};
use eframe::wgpu;

// Ensure NVIDIA Optimus & AMD PowerXpress laptops always expose the discrete GPU to Vulkan/CUDA
// without requiring users to touch Windows Graphics Settings. The GUI itself explicitly selects
// a CPU software adapter (WARP / llvmpipe) below so compute gets 100% exclusive GPU access.
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

fn adapter_rank(device_type: wgpu::DeviceType, prefer_cpu: bool) -> u8 {
    if prefer_cpu {
        match device_type {
            wgpu::DeviceType::Cpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::DiscreteGpu => 4,
        }
    } else {
        match device_type {
            wgpu::DeviceType::IntegratedGpu => 0,
            wgpu::DeviceType::DiscreteGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        }
    }
}

fn format_adapter_info(info: &wgpu::AdapterInfo) -> String {
    let kind = match info.device_type {
        wgpu::DeviceType::Cpu => "CPU SOFTWARE",
        wgpu::DeviceType::IntegratedGpu => "INTEGRATED GPU",
        wgpu::DeviceType::DiscreteGpu => "DISCRETE GPU",
        wgpu::DeviceType::VirtualGpu => "VIRTUAL GPU",
        wgpu::DeviceType::Other => "OTHER",
    };
    format!("{} [{}]", info.name, kind)
}

fn main() -> eframe::Result<()> {
    // winit 0.30 only implements file drag-and-drop (XDND) on X11/XWayland, not native Wayland.
    // Prefer X11/XWayland when DISPLAY is available so drag-and-drop works on all Linux desktops
    // (GNOME, KDE, Fedora, Ubuntu, Arch); users can opt into Wayland via DEFORMATOR_WAYLAND=1.
    #[cfg(target_os = "linux")]
    if std::env::var_os("DEFORMATOR_WAYLAND").is_none()
        && std::env::var_os("DISPLAY").is_some()
        && std::env::var_os("WAYLAND_DISPLAY").is_some()
    {
        // SAFETY: called at startup before any worker threads are spawned.
        unsafe { std::env::remove_var("WAYLAND_DISPLAY") };
    }

    // When launched as a macOS `.app` bundle from Finder, CWD defaults to read-only `/`.
    // Move CWD into a guaranteed writable user directory so neither outputs nor caches hit os error 30.
    if let Ok(cwd) = std::env::current_dir() {
        if cwd.as_os_str() == "/" {
            let out_dir = deformator_engine::default_output_dir();
            let _ = std::fs::create_dir_all(&out_dir);
            let _ = std::env::set_current_dir(&out_dir);
        }
    }

    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let app_settings = settings::AppSettings::load();
    app_settings.apply_runtime();

    let prefer_cpu_gui = app_settings.gui_cpu_renderer;
    let gui_adapter_label = Arc::new(Mutex::new("AUTO".to_string()));
    let gui_adapter_label_cb = Arc::clone(&gui_adapter_label);

    let mut wgpu_setup = WgpuSetupCreateNew::without_display_handle();
    wgpu_setup.power_preference = wgpu::PowerPreference::LowPower;
    wgpu_setup.native_adapter_selector = Some(Arc::new(move |adapters, surface| {
        let mut candidates: Vec<&wgpu::Adapter> = adapters
            .iter()
            .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
            .collect();
        if candidates.is_empty() {
            candidates = adapters.iter().collect();
        }
        candidates.sort_by_key(|a| adapter_rank(a.get_info().device_type, prefer_cpu_gui));
        if let Some(best) = candidates.into_iter().next() {
            if let Ok(mut guard) = gui_adapter_label_cb.lock() {
                *guard = format_adapter_info(&best.get_info());
            }
            Ok(best.clone())
        } else {
            Err("No compatible wgpu adapter found for GUI".to_string())
        }
    }));

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Deformator")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([1060.0, 680.0])
            .with_drag_and_drop(true),
        wgpu_options: WgpuConfiguration {
            wgpu_setup: WgpuSetup::CreateNew(wgpu_setup),
            ..Default::default()
        },
        ..Default::default()
    };

    let initial_file = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file());

    eframe::run_native(
        "Deformator",
        options,
        Box::new(move |cc| {
            Ok(Box::new(app::DeformatorApp::new(
                cc,
                initial_file,
                app_settings,
                gui_adapter_label,
            )))
        }),
    )
}
