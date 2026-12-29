# Broadtray

**Zero-GPU, 3 MB real-time neural noise removal and optional target-speaker voice filtering for your microphone — in a Windows tray icon and nothing else.**

Broadtray runs 48 kHz **DPDFNet2-48kHz-HR** and optional **CAM++** speaker verification purely in Rust on the CPU (AVX2+FMA+F16C), with zero CUDA/TensorRT dependencies, zero VRAM usage, zero settings windows, and event-driven WASAPI idle sleep.

## Highlights vs. NVIDIA Broadcast

| Metric | NVIDIA Audio Effects SDK | Broadtray |
|---|---:|---:|
| **Streaming Private RAM** | 629 MB | **3.38 MB** *(186× lower)* |
| **Post-Stream Idle RAM** | 298 MB | **3.30 MB** *(90× lower)* |
| **Dedicated + Shared VRAM** | 301 MB | **0 MB** |
| **GPU Utilization** | 12.4% | **0.0%** |
| **Idle CPU & Polling Wakeups** | 0.06% (250 ms poll) | **0.00%** *(0 wakeups)* |
| **Desk Thumps & Claps (SI-SDR)** | +14.2 dB | **+25.3 dB** *(+11.1 dB)* |
| **Music Bleed +3 dB (SI-SDR)** | +8.4 dB | **+14.2 dB** *(+5.8 dB)* |
| **0 dB Multi-Noise Chaos (SI-SDR)** | +18.8 dB | **+22.1 dB** *(+3.3 dB)* |
| **Real Fan Noise (DNSMOS OVRL)** | 3.213 | **3.321** |
| **Background Speaker Mute (CAM++)** | 0.0 dB | **−36.5 dB** *(optional)* |

See [`benchmarks/README.md`](benchmarks/README.md) for the full 9-scenario torture suite, `cargo bench` latency percentiles (`1.24 ms` per 10 ms frame), and reproduction scripts.

## Features

- **Tray-only UX:** No main window, no Electron/WebView, no update nags. Right-click the tray icon to switch microphones, toggle the voice filter, or quit.
- **Follows your Windows default mic:** Automatically tracks external mic switchers (Stream Deck, Wave Link, Windows Sound settings) in ~70 ms, or pin a specific mic from the tray menu.
- **Instant idle release:** Uses `IAudioSessionNotification` / `IAudioSessionEvents` on the virtual cable — only opens your microphone while an app is actively recording, and releases it in ~9 ms when the app stops.
- **Optional Voice Filter (only my voice):** Right-click the tray icon → **Enroll voice filter (20s)** and speak naturally. Silences are skipped automatically, and Broadtray builds a multi-prototype CAM++ voiceprint (saved in `%APPDATA%\Broadtray\voiceprint.bin`) to mute background speakers by −36.5 dB while holding natural pauses open for your voice. When disabled or un-enrolled, CAM++ consumes zero CPU and zero working set.

## Setup

1. Install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free) and restart if prompted.
2. Leave exclusive mode enabled on the **CABLE Input** playback device and run `broadtray.exe`.
3. Select **CABLE Output (VB-Audio Virtual Cable)** as your microphone in Discord, OBS, or your meeting app.

### Sharing your whole screen

Broadtray sends the filtered mic directly to the cable using WASAPI exclusive mode at 48 kHz, 24-bit stereo. This keeps it out of the Windows playback mix that screen sharing can capture. Use your normal headphones or speakers for desktop and call audio. The physical microphone and **CABLE Output** stay shared, so several apps can use them at once.

Some VB-CABLE versions also expose **CABLE In 16ch** on the same driver. Windows can still capture the mic through that second playback device. If you only use the standard cable, disable **CABLE In 16ch** under **Sound → Playback**. Leave **CABLE Input** and **CABLE Output** enabled. Check this setting again if you reinstall the driver.

While an app is listening, Broadtray needs the cable's playback side to itself. If the tray icon shows an exclusive access error, close other apps playing into the cable and check **Sound → Playback → CABLE Input → Properties → Advanced → Allow applications to take exclusive control of this device**. Broadtray retries automatically. It never switches to shared playback, which could put your voice in the stream again.

## Building & Benchmarking

Requires Rust 1.91+ on Windows (`x86_64-pc-windows-msvc`):

```powershell
# Build single self-contained release binary (~13.4 MB with both models embedded)
cargo build --release

# Run unit tests (including ONNX golden parity & AVX2-vs-scalar checks)
cargo test --release

# Benchmark DPDFNet2 + CAM++ latency on your CPU
cargo bench
```

## Architecture

- [`src/denoiser.rs`](src/denoiser.rs): Pure-Rust causal 48 kHz **DPDFNet2-48kHz-HR** (`assets/dpdfnet2_weights.bin`, FP16 `.rdata` weights, 6×2 tiled AVX2+FMA+F16C GEMM + scalar fallback, zero allocations per frame).
- [`src/voiceprint.rs`](src/voiceprint.rs): Pure-Rust **CAM++** (`assets/campp_weights.bin`, per-channel INT8 `.rdata` weights, Kaldi 80-mel FBank + CMN, 15-tap 48→16 kHz FIR decimator, lock-free background verifier thread with pause-boundary utterance windowing).
- [`src/audio.rs`](src/audio.rs): Single-threaded WASAPI capture/render pipeline with adaptive clock-drift resampling, event-driven idle sleep, and automatic recovery from device/cable disconnects.
- [`src/main.rs`](src/main.rs): Minimal Win32 tray icon and popup menu.

## Licenses & Attribution

Broadtray is licensed under the MIT License ([LICENSE](LICENSE)). Embedded model weights and architectures are Apache-2.0 — see [NOTICE](NOTICE) and [LICENSE-APACHE](LICENSE-APACHE) for full attribution and license text.
