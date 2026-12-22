# Broadtray Benchmarks

All measurements below were captured on Windows 11 (`x86_64`) on an **AMD Ryzen 7 7800X3D** (8C/16T, AVX2+FMA+F16C) and **NVIDIA GeForce RTX 40-series GPU** (used as the baseline for NVIDIA Broadcast / Audio Effects SDK `denoiser_48k.trtpkg`).

---

## 1. Live 3-State Resource Footprint vs. NVIDIA Audio Effects SDK

Measured end-to-end with [`bench_live.py`](bench_live.py) across cold idle (no listener), active streaming (an app recording `CABLE Output`), and post-stream idle (after the listener stops):

| Metric | NVIDIA Audio Effects SDK (v0.1) | Broadtray DPDFNet2 (v0.2) | Delta |
|---|---:|---:|---:|
| **Cold idle — Private RAM** | 2.15 MB | **2.07 MB** | −4% |
| **Cold idle — CPU (% of 1 core)** | 0.07% (250 ms polling) | **0.00%** (event-driven) | 0 wakeups |
| **Streaming — Private RAM** | 629.27 MB | **3.38 MB** | **186× lower** |
| **Streaming — Working Set** | 355.87 MB | **20.39 MB** | **17.5× lower** |
| **Streaming — Dedicated VRAM** | 225.2 MB | **0.0 MB** | **−100%** |
| **Streaming — Shared VRAM** | 76.0 MB | **0.0 MB** | **−100%** |
| **Streaming — GPU Engine %** | 12.36% | **0.00%** | **−100%** |
| **Streaming — Loaded DLLs (CUDA/TRT)** | 71 (7 CUDA/TRT) | **37 (0 CUDA/TRT)** | **0 GPU deps** |
| **Streaming — Threads / Handles** | 19 / 452 | **9 / 239** | −53% / −47% |
| **Streaming — CPU (% of 1 core)** | 0.82% (GPU-offloaded) | **12–16%** (~1% total CPU) | Zero GPU |
| **Stop → Mic Release Latency** | 65.6 ms | **9.2 ms** | **7× faster** |
| **Post-stream idle — Private RAM** | 298.08 MB | **3.30 MB** | **90× lower** |
| **Post-stream idle — CPU** | 0.06% | **0.00%** | 0 wakeups |

### Why private RAM stays ~2–3 MB
1. Both neural networks (`assets/dpdfnet2_weights.bin` in FP16 = 5.21 MB, `assets/campp_weights.bin` in per-channel INT8 = 7.47 MB) are embedded read-only via `include_bytes!` into the PE `.rdata` section — file-backed by Windows, consuming **0 bytes of private heap**.
2. When the optional voice filter is disabled or un-enrolled, Windows never demand-pages `campp_weights.bin` into the working set.
3. No TensorRT, CUDA, cuBLAS, cuFFT, ONNX Runtime, or Electron/WebView runtime is loaded.

---

## 2. Pure-Rust Inference Latency (`cargo bench`)

Reproduce on your own CPU with `cargo bench`:

```text
Broadtray Inference Benchmark
=============================
Denoiser heap struct size : 83.3 KB (+ pre-allocated scratch buffers)
CPU SIMD backend          : AVX2 + FMA + F16C

1. DPDFNet2-48kHz-HR (500 x 10 ms frames @ 48 kHz):
   mean=1.244 ms  p50=1.195 ms  p95=1.583 ms  p99=1.857 ms  max=2.071 ms
   RTF=0.1244 (12.4% of 1 CPU core, budget=10.000 ms/frame)

2. Decimator3x (48 kHz -> 16 kHz, 15-tap FIR):
   mean=1.54 us / 10 ms frame (0.0154% of 1 core)

3. CAM++ Speaker Embedding (per-channel INT8, 16 kHz Kaldi 80-mel FBank):
   0.5 s utterance: mean=10.89 ms  p50=9.60 ms  p95=18.10 ms
   0.9 s live gate: mean=15.94 ms  p50=15.83 ms  p95=16.72 ms
   2.0 s enroll   : mean=34.60 ms  p50=34.59 ms  p95=35.72 ms
```

CAM++ runs asynchronously on a dedicated background thread only while speech is detected (0% CPU during silence), so it never adds jitter to the WASAPI Pro Audio thread.

---

## 3. 9-Scenario 48 kHz Edge-Case Torture Suite

Full machine-readable scores are in [`torture_results.json`](torture_results.json). Perceptual quality is scored with official Microsoft **DNSMOS P.835 (`OVRL`, 1–5 scale)** and lag-aligned ground-truth **SI-SDR (dB, higher is cleaner)** where clean references exist:

| Scenario | Metric | NVIDIA Denoise | Broadtray v1 (DF3) | Broadtray DPDFNet2 (Rust) | Broadtray + CAM++ Gate |
|---|---|---:|---:|---:|---:|
| **01. Real Fan Noise** | DNSMOS OVRL | 3.213 | 3.187 | **3.321** | *(mutes non-target)* |
| **02. Mechanical Typing** | DNSMOS OVRL | 3.433 | 3.422 | **3.457** | *(mutes non-target)* |
| **03. 0 dB Multi-Noise Chaos** | OVRL / SI-SDR | 2.895 / +18.8 dB | 3.135 / +20.0 dB | **3.146 / +22.1 dB** | **3.146 / +22.1 dB** |
| **04. Desk Thumps & Claps** | OVRL / SI-SDR | 3.149 / +14.2 dB | 3.197 / +11.8 dB | **3.168 / +25.3 dB** | 3.167 / +24.5 dB |
| **05. Heavy Room Reverb (0.79 s)** | OVRL / SI-SDR | 1.953 / −6.8 dB | **2.537** / −6.7 dB | 2.291 / **−6.6 dB** | 2.284 / −6.6 dB |
| **06. Music Bleed (+3 dB)** | OVRL / SI-SDR | 1.969 / +8.4 dB | 2.820 / +12.4 dB | **2.945 / +14.2 dB** | **2.945 / +14.2 dB** |
| **07. Whisper (−3 dB SNR)** | OVRL / SI-SDR | 2.503 / +7.5 dB | **2.766** / +8.2 dB | 2.733 / **+10.8 dB** | 2.740 / +10.4 dB |
| **08. Alternating Bg Speaker** | Bg Mute (causal steady-state) | 0.0 dB | 0.2 dB | 0.1 dB | **−36.5 dB** *(~0.35 s switch)* |
| **09. Overlapping Bg Speaker** | SI-SDR | +0.3 dB | +1.0 dB | **+2.4 dB** | −2.2 dB *(single-mic gating limit)* |

> **Honest note on Scenario 08 & 09:** On alternating background speakers (roommate talking between your turns, TV dialogue, nearby phone call), the causal CAM++ gate suppresses non-target turns by **−36.5 dB** steady-state (~0.35 s onset when a turn begins with zero pause after your voice, immediate on turns separated by a ≥200 ms gap). On *simultaneously overlapping* speakers from a single mono microphone (Scenario 09), scalar gating cannot separate overlapping voices without attenuating the target too.

---

## 4. Reproducing

### Inference latency (any Windows/Linux/macOS machine with Rust 1.91+)
```powershell
cargo bench
```

### Live 3-state Windows RAM / VRAM / GPU benchmark
Requires VB-Audio Virtual Cable and `ffmpeg` on `PATH`:
```powershell
cargo build --release
uv run --with psutil --with pycaw --with comtypes python benchmarks/bench_live.py target/release/broadtray.exe
```
