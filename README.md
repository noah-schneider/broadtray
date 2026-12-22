# Broadtray

Zero-GPU real-time neural noise removal and optional target-speaker voice filtering for your microphone, in a Windows tray icon and nothing else.

- Follows your Windows default microphone, or right-click the icon to pick one.
- Uses **DPDFNet2-48kHz-HR** (48 kHz causal Dual-Path RNN + Deep Filtering) and optional **CAM++** target-speaker voice filtering, both running purely in Rust on the CPU (AVX2+FMA+F16C) with **0% GPU usage and 0 MB VRAM**.
- Uses the microphone only while an app is listening on the virtual cable, and sleeps event-driven with zero polling wakeups and ~2–3 MB private RAM when idle.
- Optional **Voice filter (only my voice)**: right-click the tray icon and choose **Enroll voice filter (20s)** to suppress background speakers by 30+ dB while letting your own voice through.

## Setup

1. Install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/) (free) and restart if prompted.
2. Run `broadtray.exe`. No CUDA, TensorRT, or NVIDIA Broadcast SDK is required.
3. Choose **CABLE Output (VB-Audio Virtual Cable)** as the microphone in Discord, OBS, or your meeting app.

## Building

Requires Rust 1.85+ on Windows (`x86_64-pc-windows-msvc`).

```powershell
cargo build --release
```

## Third-party models and licenses

Broadtray itself is MIT-licensed ([LICENSE](LICENSE)). Embedded model weights and architectures are licensed under Apache-2.0 — see [NOTICE](NOTICE) for full attribution.
