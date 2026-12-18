#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod app;
mod audio_player;
mod theme;
mod widgets;

use eframe::egui;

fn main() -> eframe::Result<()> {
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

    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Deformator")
            .with_inner_size([1360.0, 860.0])
            .with_min_inner_size([1060.0, 680.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };

    let initial_file = std::env::args_os()
        .nth(1)
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_file());

    eframe::run_native(
        "Deformator",
        options,
        Box::new(move |cc| Ok(Box::new(app::DeformatorApp::new(cc, initial_file)))),
    )
}
