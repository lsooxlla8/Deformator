use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

// Ensure NVIDIA Optimus & AMD PowerXpress laptops expose the discrete GPU to Vulkan/CUDA
// without requiring users to configure Windows Graphics Settings.
#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub static NvOptimusEnablement: u32 = 1;

#[cfg(target_os = "windows")]
#[unsafe(no_mangle)]
pub static AmdPowerXpressRequestHighPerformance: u32 = 1;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand, ValueEnum};
use deformator_audio::{OutputFormat, decode_media, write_audio};
use deformator_engine::{
    DeFormerModel, DevicePreference, OFFICIAL_MODELS, Precision, Separator, default_models_dir,
    download_model, find_model, is_model_installed, model_path, resolve_device,
};
use deformator_pt::{DeFormerCheckpoint, SLOT_NAMES};
use indicatif::{ProgressBar, ProgressStyle};

#[derive(Parser)]
#[command(
    name = "deformator",
    version,
    about = "Zero-Python 12-stem music & video source separation powered by Meta DeFormer on Rust + Burn"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Separate audio or video files into up to 12 instrument stems
    Separate {
        /// Input audio or video files (mp3, wav, flac, m4a, ogg, mp4, mov, mkv, webm, ...)
        #[arg(required = true)]
        inputs: Vec<PathBuf>,

        /// Model ID (deformer_s, deformer_m, deformer_paper_adv, deformer_paper) or path to local .pt file
        #[arg(short, long, default_value = "deformer_s")]
        model: String,

        /// Output directory (default: `<input_dir>/<filename>_stems`)
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// Comma-separated subset of stems (default: all 12)
        #[arg(long)]
        stems: Option<String>,

        /// Window overlap in [0.0, 1.0)
        #[arg(long, default_value_t = 0.5)]
        overlap: f32,

        /// Compute device
        #[arg(long, value_enum, default_value_t = CliDevice::Auto)]
        device: CliDevice,

        /// Floating-point precision
        #[arg(long, value_enum, default_value_t = CliPrecision::Auto)]
        precision: CliPrecision,

        /// Output audio format
        #[arg(long, value_enum, default_value_t = CliFormat::Wav)]
        format: CliFormat,

        /// Optional start time in seconds (for preview clips)
        #[arg(long)]
        start: Option<f64>,

        /// Optional duration in seconds (for preview clips)
        #[arg(long)]
        duration: Option<f64>,

        /// Optional Hugging Face token (also reads HF_TOKEN env var)
        #[arg(long, env = "HF_TOKEN")]
        hf_token: Option<String>,
    },

    /// Manage official DeFormer checkpoints
    Models {
        #[command(subcommand)]
        action: ModelAction,
    },

    /// Benchmark one 4-second window on the selected device and precision
    Bench {
        /// Model ID or local .pt path
        #[arg(default_value = "deformer_s")]
        model: String,

        #[arg(long, value_enum, default_value_t = CliDevice::Auto)]
        device: CliDevice,

        #[arg(long, value_enum, default_value_t = CliPrecision::Auto)]
        precision: CliPrecision,

        /// Number of stems to decode (1..=12)
        #[arg(long, default_value_t = 12)]
        stems: usize,
    },

    /// Internal numerical parity helper: run one segment from raw f32 stereo input to raw f32 output
    #[command(hide = true)]
    Parity {
        #[arg(long)]
        ckpt: PathBuf,
        #[arg(long)]
        input_raw: PathBuf,
        #[arg(long)]
        out_raw: PathBuf,
        #[arg(long, value_enum, default_value_t = CliDevice::Cpu)]
        device: CliDevice,
        #[arg(long, value_enum, default_value_t = CliPrecision::Fp32)]
        precision: CliPrecision,
    },
}

#[derive(Subcommand)]
enum ModelAction {
    /// List available official checkpoints and installation status
    List,
    /// Download a checkpoint from Hugging Face and verify SHA-256
    Download {
        /// Model ID (deformer_s, deformer_m, deformer_paper_adv, deformer_paper)
        id: String,
        #[arg(long, env = "HF_TOKEN")]
        hf_token: Option<String>,
    },
}

#[derive(Clone, Copy, ValueEnum)]
enum CliDevice {
    Auto,
    Gpu,
    Cpu,
}

impl From<CliDevice> for DevicePreference {
    fn from(v: CliDevice) -> Self {
        match v {
            CliDevice::Auto => DevicePreference::Auto,
            CliDevice::Gpu => DevicePreference::Gpu,
            CliDevice::Cpu => DevicePreference::Cpu,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliPrecision {
    Auto,
    Fp32,
    Fp16,
    Bf16,
}

impl CliPrecision {
    fn resolve(self, device_pref: CliDevice) -> Precision {
        match self {
            CliPrecision::Fp32 => Precision::F32,
            CliPrecision::Fp16 => Precision::F16,
            CliPrecision::Bf16 => Precision::BF16,
            CliPrecision::Auto => match device_pref {
                CliDevice::Cpu => Precision::F32,
                CliDevice::Auto | CliDevice::Gpu => Precision::F16,
            },
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum CliFormat {
    Wav,
    Wav24,
    Flac,
}

impl From<CliFormat> for OutputFormat {
    fn from(v: CliFormat) -> Self {
        match v {
            CliFormat::Wav => OutputFormat::WavF32,
            CliFormat::Wav24 => OutputFormat::WavPcm24,
            CliFormat::Flac => OutputFormat::Flac24,
        }
    }
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Models { action } => handle_models(action),
        Commands::Separate {
            inputs,
            model,
            out,
            stems,
            overlap,
            device,
            precision,
            format,
            start,
            duration,
            hf_token,
        } => handle_separate(
            inputs,
            &model,
            out.as_deref(),
            stems.as_deref(),
            overlap,
            device,
            precision,
            format,
            start,
            duration,
            hf_token.as_deref(),
        ),
        Commands::Bench {
            model,
            device,
            precision,
            stems,
        } => handle_bench(&model, device, precision, stems),
        Commands::Parity {
            ckpt,
            input_raw,
            out_raw,
            device,
            precision,
        } => handle_parity(&ckpt, &input_raw, &out_raw, device, precision),
    }
}

fn handle_models(action: ModelAction) -> Result<()> {
    let dir = default_models_dir();
    match action {
        ModelAction::List => {
            println!("Models directory: {}", dir.display());
            println!("License: CC-BY-NC 4.0 (Meta FAIR, non-commercial use)\n");
            println!(
                "{:<20} {:<10} {:<10} {:<10} {:<12} {}",
                "ID", "Status", "Size", "cSDR", "TFLOPs/4s", "Description"
            );
            for m in OFFICIAL_MODELS {
                let status = if is_model_installed(&dir, m) {
                    "installed"
                } else {
                    "not found"
                };
                println!(
                    "{:<20} {:<10} {:>6.0} MB  {:>5.2} dB   {:>6.1}      {}",
                    m.id,
                    status,
                    m.approx_size_bytes as f64 / 1e6,
                    m.csdr_all,
                    m.tflops_per_window,
                    m.description
                );
            }
            Ok(())
        }
        ModelAction::Download { id, hf_token } => {
            let spec = find_model(&id).with_context(|| {
                format!("unknown model '{id}'. Run `deformator models list` to see available IDs.")
            })?;
            download_with_bar(spec, &dir, hf_token.as_deref())?;
            Ok(())
        }
    }
}

fn download_with_bar(
    spec: &deformator_engine::ModelSpec,
    dir: &Path,
    hf_token: Option<&str>,
) -> Result<PathBuf> {
    println!(
        "Downloading {} ({:.1} MB) from Hugging Face [CC-BY-NC 4.0]...",
        spec.filename,
        spec.approx_size_bytes as f64 / 1e6
    );
    let pb = ProgressBar::new(spec.approx_size_bytes);
    pb.set_style(
        ProgressStyle::with_template(
            "{spinner:.green} [{elapsed_precise}] [{wide_bar:.cyan/blue}] {bytes}/{total_bytes} ({bytes_per_sec}, ETA {eta})",
        )?
        .progress_chars("#>-"),
    );
    let path = download_model(spec, dir, hf_token, None, |p| {
        if p.total_bytes > 0 {
            pb.set_length(p.total_bytes);
        }
        pb.set_position(p.downloaded_bytes);
    })?;
    pb.finish_with_message("Verified SHA-256!");
    println!("Saved to {}", path.display());
    Ok(path)
}

fn resolve_checkpoint_path(model_arg: &str, hf_token: Option<&str>) -> Result<PathBuf> {
    let candidate = PathBuf::from(model_arg);
    if candidate.is_file() {
        return Ok(candidate);
    }
    let dir = default_models_dir();
    if let Some(spec) = find_model(model_arg) {
        let p = model_path(&dir, spec);
        if is_model_installed(&dir, spec) {
            return Ok(p);
        }
        return download_with_bar(spec, &dir, hf_token);
    }
    bail!(
        "Model '{model_arg}' not found as a local file or official model ID. Run `deformator models list`."
    );
}

#[allow(clippy::too_many_arguments)]
fn handle_separate(
    inputs: Vec<PathBuf>,
    model_arg: &str,
    out_dir: Option<&Path>,
    stems_arg: Option<&str>,
    overlap: f32,
    device_cli: CliDevice,
    precision_cli: CliPrecision,
    format: CliFormat,
    start_sec: Option<f64>,
    duration_sec: Option<f64>,
    hf_token: Option<&str>,
) -> Result<()> {
    let ckpt_path = resolve_checkpoint_path(model_arg, hf_token)?;
    let (device, device_name) = resolve_device(device_cli.into());
    let precision = precision_cli.resolve(device_cli);

    println!(
        "Loading {} on {} ({})...",
        ckpt_path.display(),
        device_name,
        precision.label()
    );
    let t_load = Instant::now();
    let mut ckpt = DeFormerCheckpoint::open(&ckpt_path)?;
    let model = DeFormerModel::from_checkpoint(&mut ckpt, device, precision)?;
    println!("Model ready in {:.2}s.", t_load.elapsed().as_secs_f64());

    let stems: Option<Vec<String>> = stems_arg.map(|s| {
        s.split(',')
            .map(|p| p.trim().to_string())
            .filter(|p| !p.is_empty())
            .collect()
    });
    if let Some(ref requested) = stems {
        for name in requested {
            if !SLOT_NAMES.contains(&name.as_str()) {
                bail!(
                    "Unknown stem '{name}'. Valid stems: {}",
                    SLOT_NAMES.join(", ")
                );
            }
        }
    }

    let separator = Separator::new(&model, overlap)?;
    let out_fmt: OutputFormat = format.into();

    for input_path in inputs {
        println!("\nDecoding {}...", input_path.display());
        let mut audio = decode_media(&input_path)
            .with_context(|| format!("failed to decode {}", input_path.display()))?;
        println!(
            "  {} ch, {} Hz, {:.2}s",
            audio.num_channels(),
            audio.sample_rate,
            audio.duration_secs()
        );

        if start_sec.is_some() || duration_sec.is_some() {
            let sr = audio.sample_rate as f64;
            let s = (start_sec.unwrap_or(0.0).max(0.0) * sr).round() as usize;
            let e = match duration_sec {
                Some(d) => s + (d.max(0.0) * sr).round() as usize,
                None => audio.num_frames(),
            };
            audio = audio.slice_frames(s, e);
            println!("  Clipped selection: {:.2}s", audio.duration_secs());
        }

        let pb = ProgressBar::new(1);
        pb.set_style(
            ProgressStyle::with_template(
                "{spinner:.green} [{elapsed_precise}] [{wide_bar:.magenta/blue}] Window {pos}/{len} ({msg})",
            )?
            .progress_chars("#>-"),
        );

        let result = separator.separate(&audio, stems.as_deref(), None, |p| {
            pb.set_length(p.total_windows as u64);
            pb.set_position(p.window_idx as u64);
            let eta_str = p
                .eta
                .map(|d| format!("ETA {:.0}s", d.as_secs_f64()))
                .unwrap_or_else(|| "estimating...".into());
            pb.set_message(format!("{:.2}s/win, {eta_str}", p.last_window_secs));
        })?;
        pb.finish_with_message("done!");

        let stem_name = input_path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("output");
        let stem_folder = match out_dir {
            Some(dir) => dir.join(format!("{stem_name}_stems")),
            None => input_path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or_else(|| Path::new("."))
                .join(format!("{stem_name}_stems")),
        };
        for (name, buf) in &result.stems {
            let file_path = stem_folder.join(format!("{name}.{}", out_fmt.extension()));
            write_audio(&file_path, buf, out_fmt)?;
        }
        println!(
            "Wrote {} stems to {}",
            result.stems.len(),
            stem_folder.display()
        );
    }

    Ok(())
}

fn handle_bench(
    model_arg: &str,
    device_cli: CliDevice,
    precision_cli: CliPrecision,
    n_stems: usize,
) -> Result<()> {
    let ckpt_path = resolve_checkpoint_path(model_arg, None)?;
    let (device, device_name) = resolve_device(device_cli.into());
    let precision = precision_cli.resolve(device_cli);

    println!(
        "Benchmarking {} on {} ({})...",
        ckpt_path.display(),
        device_name,
        precision.label()
    );
    let t0 = Instant::now();
    let mut ckpt = DeFormerCheckpoint::open(&ckpt_path)?;
    let model = DeFormerModel::from_checkpoint(&mut ckpt, device, precision)?;
    println!("Loaded weights in {:.2}s", t0.elapsed().as_secs_f64());

    let seg = model.config.segment_samples;
    let mix = vec![vec![0.01f32; seg]; model.config.audio_channels];
    let slots: Vec<usize> = (0..n_stems.clamp(1, model.config.sources.len())).collect();

    println!("Running warmup window (JIT kernel compile + autotune)...");
    let t_warm = Instant::now();
    let mut last_ts = Instant::now();
    let _ = model.forward_segment_with_telemetry(&mix, &slots, None, |stage| {
        let dt = last_ts.elapsed().as_secs_f64();
        last_ts = Instant::now();
        eprintln!("  [warm +{dt:>5.2}s] {stage:?}");
    })?;
    println!("Warmup finished in {:.2}s", t_warm.elapsed().as_secs_f64());

    println!("Running timed 4.0s window...");
    let t_run = Instant::now();
    let mut last_ts = Instant::now();
    let _ = model.forward_segment_with_telemetry(&mix, &slots, None, |stage| {
        let dt = last_ts.elapsed().as_secs_f64();
        last_ts = Instant::now();
        eprintln!("  [run  +{dt:>5.2}s] {stage:?}");
    })?;
    let secs = t_run.elapsed().as_secs_f64();
    println!("Timed window (4.0s audio, {} stems): {:.2}s", slots.len(), secs);
    println!(
        "Estimated 3-minute song: {:.1} min (overlap=0.5, 89 windows) | {:.1} min (overlap=0.25, 60 windows)",
        secs * 89.0 / 60.0,
        secs * 60.0 / 60.0
    );
    Ok(())
}

fn handle_parity(
    ckpt_path: &Path,
    input_raw: &Path,
    out_raw: &Path,
    device_cli: CliDevice,
    precision_cli: CliPrecision,
) -> Result<()> {
    let (device, device_name) = resolve_device(device_cli.into());
    let precision = precision_cli.resolve(device_cli);
    println!(
        "Running parity check on {} ({})...",
        device_name,
        precision.label()
    );
    let mut ckpt = DeFormerCheckpoint::open(ckpt_path)?;
    let model = DeFormerModel::from_checkpoint(&mut ckpt, device, precision)?;

    let raw_bytes = fs::read(input_raw)?;
    let seg = model.config.segment_samples;
    let n_ch = model.config.audio_channels;
    let expected_bytes = n_ch * seg * 4;
    if raw_bytes.len() != expected_bytes {
        bail!(
            "input_raw byte length {} != expected {}",
            raw_bytes.len(),
            expected_bytes
        );
    }

    let mut mix = vec![Vec::with_capacity(seg); n_ch];
    for c in 0..n_ch {
        for i in 0..seg {
            let off = (c * seg + i) * 4;
            mix[c].push(f32::from_le_bytes([
                raw_bytes[off],
                raw_bytes[off + 1],
                raw_bytes[off + 2],
                raw_bytes[off + 3],
            ]));
        }
    }

    let slots: Vec<usize> = (0..model.config.sources.len()).collect();
    let stems = model.forward_segment(&mix, &slots, None)?;

    let mut out_bytes = Vec::with_capacity(slots.len() * n_ch * seg * 4);
    for stem in &stems {
        for ch in stem {
            for &sample in ch {
                out_bytes.extend_from_slice(&sample.to_le_bytes());
            }
        }
    }
    fs::write(out_raw, out_bytes)?;
    println!("Wrote {} bytes to {}", stems.len() * n_ch * seg * 4, out_raw.display());
    Ok(())
}
