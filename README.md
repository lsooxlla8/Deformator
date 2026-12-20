# Deformator

![Deformator interface](docs/deformator-ui.png)

**Deformator** is a cross-platform, zero-Python desktop application and CLI for
12-stem music and video source separation, written in pure Rust and powered by
Meta FAIR's **DeFormer** architecture on **Burn + CubeCL**.

Drop any audio or video file (`MP3`, `WAV`, `FLAC`, `M4A`, `AAC`, `ALAC`,
`OGG`, `AIFF`, `CAF`, `MP4`, `MOV`, `MKV`, `WebM`) straight into the window —
audio tracks are decoded natively in Rust without Python or bundled FFmpeg
sidecars, separated on your GPU (**native Apple `MPSGraph` Metal** on macOS,
**Vulkan SPIR-V Tensor Cores (`VK_KHR_cooperative_matrix`)** via Burn + CubeCL
on Windows & Linux, or optional **NVIDIA CUDA**, with a pure-Rust **Burn Flex**
CPU fallback), and written right next to the input file into `<filename>_stems/`.

The interface gives you a live DSP & neural telemetry pipeline (real stereo PCM
oscilloscope, calibrated 4096-pt FFT spectrum, DeFormer 3-band Parseval energy
meters, M/S goniometer & phase correlation, and active layer/slot telemetry), a
GPU-shaded Peak+RMS waveform scope with 3-band spectral strip, `Space`
playback, and `IN`/`OUT` trimming, one-click Hugging Face checkpoint downloads
with SHA-256 verification, and an integrated 12-channel live stem mixer
(`Solo`, `Mute`, `Gain`, peak meters, and custom mixdown export).

The inference engine matches official PyTorch `DeFormer` to **`-132 dB`**
(null-test residual in `FP32` on both CPU and Apple Metal) and uses Q-tiled
micro-batched attention (`< 96 MB` peak attention scratchpad) and streaming
`.pt` loading to keep memory footprint tight across all model sizes.

## Thanks and third-party code

- [DeFormer](https://github.com/facebookresearch/DeFormer) by Or Tal, Yossi Adi,
  and Meta FAIR — architecture and official pre-trained checkpoints (`CC-BY-NC 4.0`).
- [Burn](https://github.com/tracel-ai/burn) and [CubeCL](https://github.com/tracel-ai/cubecl)
  — pure-Rust deep learning framework and multi-platform GPU kernel compiler (`MIT / Apache-2.0`).
- [Symphonia](https://github.com/pdeljanov/Symphonia) — pure-Rust multimedia
  demuxer and audio decoder (`MPL-2.0`).
- [Rubato](https://github.com/HEnquist/rubato) — high-precision FFT and sinc
  audio resampler (`MIT`).
- [egui / eframe](https://github.com/emilk/egui) — immediate-mode native GUI
  framework (`MIT / Apache-2.0`).
- [JetBrains Mono](https://github.com/JetBrains/JetBrainsMono) — OFL 1.1 font.
- Exact components and licences:
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).

## Stems

1. Drums
2. Bass
3. Vocals
4. Piano
5. Acoustic Guitar (`ac_guitar`)
6. Electric Guitar (`e_guitar`)
7. Wind
8. Pitched Percussion (`pitched_perc`)
9. Keys
10. Sitar
11. Sound Effects (`sfx`)
12. Strings

## Models

Checkpoints are downloaded directly on demand from
[`facebook/DeFormer`](https://huggingface.co/facebook/DeFormer) inside the app
(or CLI) and verified against Meta's official SHA-256 checksums:

| Model | Parameters | Size | cSDR (All) | Compute / 4s window |
|---|---:|---:|---:|---:|
| `deformer_s` | 46.0M | 184 MB | 7.36 dB | ~51 TFLOPs |
| `deformer_m` | 152.5M | 610 MB | 7.88 dB | ~168 TFLOPs |
| `deformer_paper_adv` | 155.8M | 623 MB | 6.96 dB | ~41 TFLOPs |
| `deformer_paper` | 155.8M | 623 MB | 6.56 dB | ~41 TFLOPs |

## Download

Pre-built installers for macOS, Windows, and Linux are published on the
[Releases page](https://github.com/lsooxlla8/Deformator/releases/latest):

| Platform | Installer / Package |
|---|---|
| **macOS (Apple Silicon)** | `Deformator-*-macos-arm64.dmg` (drag to Applications) |
| **macOS (Intel)** | `Deformator-*-macos-x86_64.dmg` |
| **Windows 10/11 (x64)** | `Deformator-*-windows-x86_64-setup.exe` or `-portable.zip` |
| **Ubuntu / Debian / Mint / Pop!_OS** | `deformator_*_amd64.deb` (`sudo apt install ./deformator_*.deb`) |
| **Fedora / RHEL / Nobara / openSUSE** | `deformator-*-1.fedora.x86_64.rpm` (`sudo dnf install ./deformator-*.rpm`) |
| **Arch / Manjaro / CachyOS** | `deformator-*-1-x86_64.pkg.tar.zst` (`sudo pacman -U deformator-*.pkg.tar.zst`) |
| **Universal Linux** | `Deformator-*-linux-x86_64.AppImage` or `.tar.gz` |

> **macOS note:** Because the `.app` bundle is ad-hoc signed, if macOS
> Gatekeeper shows a warning on first launch, run
> `xattr -cr /Applications/Deformator.app` once.

## Build

```sh
cargo test --workspace
cargo build --release --workspace
```

On macOS, package a native Finder-launchable `.app` bundle:

```sh
./scripts/bundle-macos.sh
open target/release/Deformator.app
```

For NVIDIA CUDA acceleration on Linux or Windows:

```sh
cargo build --release --workspace --features deformator-engine/cuda
```

## Usage

### Desktop App

```sh
# macOS
open target/release/Deformator.app

# Linux / Windows
./target/release/deformator-app
```

### CLI

```sh
# List and download official checkpoints
./target/release/deformator models list
./target/release/deformator models download deformer_s

# Separate audio or video (writes <filename>_stems/ next to the input file)
./target/release/deformator separate track.mp3 -m deformer_s --format flac
./target/release/deformator separate video.mp4 -m deformer_s --stems vocals,drums --overlap 0.25

# Benchmark a 4-second window on your GPU/CPU
./target/release/deformator bench deformer_s
```

## Licence

Deformator source code is open source under the `MIT` licence (see
[`LICENSE`](LICENSE)). Meta FAIR's DeFormer model weights are not bundled in
this repository; when downloaded by the user from Hugging Face, they remain
subject to Meta's `CC-BY-NC 4.0` (Non-Commercial) licence. See
[`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
