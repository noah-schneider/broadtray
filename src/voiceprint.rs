//! Pure-Rust CAM++ speaker verification (`voxceleb_campp`, Apache-2.0) and real-time voiceprint
//! gate running on the CPU with zero GPU usage.
//!
//! Model weights (per-channel INT8 matrices + FP32 scales/biases/BN parameters) are embedded
//! read-only in `.rdata`. When the voice filter is disabled or no voiceprint is enrolled, the
//! weight pages are never touched and runtime overhead is zero.

use std::{
    env,
    f64::consts::PI,
    fs, io,
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU32, Ordering::*},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use realfft::{RealFftPlanner, RealToComplex, num_complex::Complex32};

use crate::{Result, denoiser::FRAME};

/// Target sample rate for CAM++ speaker verification (exact 3× decimation from 48 kHz).
pub const SR_16K: usize = 16_000;
pub const FRAME_16K: usize = FRAME / 3; // 160 samples (10 ms)
pub const EMBED_DIM: usize = 512;

/// Target active voiced speech required to build a high-accuracy multi-prototype voiceprint.
pub const ENROLL_VOICED_SECS: usize = 20;
pub const ENROLL_VOICED_SAMPLES: usize = ENROLL_VOICED_SECS * SR_16K;

/// Minimum RMS of denoised 16 kHz audio to treat a frame as active speech (~ -42 dBFS).
const VAD_RMS_THRESHOLD: f32 = 0.008;

/// Attenuation applied to confirmed non-target speakers (-36.5 dB).
const MUTE_GAIN: f32 = 0.015;

/// How long to hold the gate open during natural pauses after confirming the enrolled speaker.
const SPEAKER_HOLD: Duration = Duration::from_millis(3_000);

/// Minimum voiced utterance length required before a low score may close the gate (550 ms).
const MIN_CLOSE_WIN: usize = SR_16K * 55 / 100;

/// Consecutive low-score checks required to break an active speaker lock.
const STRIKES_TO_MUTE: u32 = 2;

// Packed CAM++ weights: 16-byte header + 7,089,440 i8 + 96,000 f32.
const WEIGHTS_LEN: usize = 7_473_456;
const HEADER_LEN: usize = 16;
const N_I8: usize = 7_089_440;
const N_F32: usize = 96_000;

#[repr(C, align(16))]
struct AlignedWeights([u8; WEIGHTS_LEN]);

static WEIGHTS_BYTES: AlignedWeights =
    AlignedWeights(*include_bytes!("../assets/campp_weights.bin"));

#[derive(Clone, Copy)]
struct QuantMat {
    w: &'static [i8],
    scale: &'static [f32],
    rows: usize,
    cols: usize,
}

#[derive(Clone, Copy)]
struct ConvLayer {
    mat: QuantMat,
    bias: &'static [f32],
}

#[derive(Clone, Copy)]
struct CamLayerW {
    bn_s: &'static [f32],
    bn_b: &'static [f32],
    l1: ConvLayer,
    loc: QuantMat, // [32, 3 * 128], no bias
    cam1: ConvLayer,
    cam2: ConvLayer,
}

struct BlockW {
    dilation: usize,
    layers: Vec<CamLayerW>,
    tr_bn_s: &'static [f32],
    tr_bn_b: &'static [f32],
    tr: ConvLayer,
}

struct CamppWeights {
    fcm: [ConvLayer; 12],
    tdnn: ConvLayer,
    blocks: [BlockW; 3],
    dense: ConvLayer,
}

impl CamppWeights {
    fn load() -> Self {
        let raw = &WEIGHTS_BYTES.0;
        debug_assert_eq!(&raw[0..4], b"CMP8");
        let f32_off = HEADER_LEN + N_I8;
        debug_assert_eq!(f32_off + N_F32 * 4, WEIGHTS_LEN);
        // SAFETY: `WEIGHTS_BYTES` is 16-byte aligned and static, `f32_off` is 4-byte aligned,
        // and Windows/x86_64 is little-endian.
        let (i8_all, f32_all) = unsafe {
            (
                std::slice::from_raw_parts(raw.as_ptr().add(HEADER_LEN).cast::<i8>(), N_I8),
                std::slice::from_raw_parts(raw.as_ptr().add(f32_off).cast::<f32>(), N_F32),
            )
        };

        let mut ic = 0usize;
        let mut fc = 0usize;
        let mut take_f32 = |n: usize| -> &'static [f32] {
            let s = &f32_all[fc..fc + n];
            fc += n;
            s
        };
        let mut take_mat = |rows: usize, cols: usize, fc_ref: &mut usize| -> QuantMat {
            let n = rows * cols;
            let w = &i8_all[ic..ic + n];
            ic += n;
            let scale = &f32_all[*fc_ref..*fc_ref + rows];
            *fc_ref += rows;
            QuantMat { w, scale, rows, cols }
        };

        // Helper macro because two closures can't mutably borrow `fc` at once.
        macro_rules! conv {
            ($rows:expr, $cols:expr) => {{
                let mat = take_mat($rows, $cols, &mut fc);
                let bias = &f32_all[fc..fc + $rows];
                fc += $rows;
                ConvLayer { mat, bias }
            }};
        }
        macro_rules! f32_slice {
            ($n:expr) => {{
                let s = &f32_all[fc..fc + $n];
                fc += $n;
                s
            }};
        }
        let _ = &mut take_f32;

        // 1. FCM: 12 Conv2d layers
        let fcm_dims: [(usize, usize); 12] = [
            (32, 9),      // 0: 1 -> 32, 3x3
            (32, 9 * 32), // 1: 32 -> 32, 3x3 s=(2,1)
            (32, 9 * 32), // 2: 32 -> 32, 3x3
            (32, 32),     // 3: 32 -> 32, 1x1 s=(2,1)
            (32, 9 * 32), // 4
            (32, 9 * 32), // 5
            (32, 9 * 32), // 6: s=(2,1)
            (32, 9 * 32), // 7
            (32, 32),     // 8: 1x1 s=(2,1)
            (32, 9 * 32), // 9
            (32, 9 * 32), // 10
            (32, 9 * 32), // 11: s=(2,1)
        ];
        let mut fcm =
            [ConvLayer { mat: QuantMat { w: &[], scale: &[], rows: 0, cols: 0 }, bias: &[] }; 12];
        for (i, &(co, ci)) in fcm_dims.iter().enumerate() {
            fcm[i] = conv!(co, ci);
        }

        // 2. TDNN: 320 -> 128, k=5
        let tdnn = conv!(128, 5 * 320);

        // 3. Three CAMDenseTDNNBlocks + TransitLayers
        let block_specs = [(12usize, 1usize), (24, 2), (16, 2)];
        let mut in_c = 128usize;
        let mut blocks_vec = Vec::with_capacity(3);
        for (num_layers, dilation) in block_specs {
            let mut layers = Vec::with_capacity(num_layers);
            for _ in 0..num_layers {
                let bn_s = f32_slice!(in_c);
                let bn_b = f32_slice!(in_c);
                let l1 = conv!(128, in_c);
                let loc = take_mat(32, 3 * 128, &mut fc);
                let cam1 = conv!(64, 128);
                let cam2 = conv!(32, 64);
                layers.push(CamLayerW { bn_s, bn_b, l1, loc, cam1, cam2 });
                in_c += 32;
            }
            let tr_bn_s = f32_slice!(in_c);
            let tr_bn_b = f32_slice!(in_c);
            let out_c = in_c / 2;
            let tr = conv!(out_c, in_c);
            in_c = out_c;
            blocks_vec.push(BlockW { dilation, layers, tr_bn_s, tr_bn_b, tr });
        }
        let blocks: [BlockW; 3] = blocks_vec.try_into().ok().unwrap();

        // 4. Dense: 1024 -> 512 (BN + Sub(mean_vec) fused)
        let dense = conv!(512, 1024);

        debug_assert_eq!(ic, N_I8);
        debug_assert_eq!(fc, N_F32);
        Self { fcm, tdnn, blocks, dense }
    }
}

/// Pure-Rust CAM++ speaker embedding extractor (`16 kHz` mono float -> `512`-D embedding).
pub struct Campp {
    w: CamppWeights,
    gemm: GemmI8Fn,
    fft: Arc<dyn RealToComplex<f32>>,
    fft_scratch: Vec<Complex32>,
    povey: [f32; 400],
    mel_fb: Vec<(usize, Vec<f32>)>, // sparse triangular mel bins: (start_bin, weights)
}

impl Campp {
    pub fn load() -> Self {
        let mut planner = RealFftPlanner::<f32>::new();
        let fft = planner.plan_fft_forward(512);
        let fft_scratch = fft.make_scratch_vec();

        // Povey window: (0.5 - 0.5*cos(2*pi*n/(N-1)))^0.85
        let mut povey = [0.0f32; 400];
        for (n, slot) in povey.iter_mut().enumerate() {
            let hann = 0.5 - 0.5 * (2.0 * PI * n as f64 / 399.0).cos();
            *slot = hann.powf(0.85) as f32;
        }

        // Kaldi 80-bin triangular mel filterbank (20 Hz .. 8000 Hz, 512-pt FFT at 16 kHz)
        let hz_to_mel = |hz: f64| 1127.0 * (1.0 + hz / 700.0).ln();
        let mel_low = hz_to_mel(20.0);
        let mel_high = hz_to_mel(8000.0);
        let mut mel_pts = [0.0f64; 82];
        for (i, p) in mel_pts.iter_mut().enumerate() {
            *p = mel_low + (mel_high - mel_low) * (i as f64 / 81.0);
        }
        let mut mel_fb = Vec::with_capacity(80);
        for m in 0..80 {
            let (left, center, right) = (mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]);
            let mut start = None;
            let mut weights = Vec::new();
            for k in 0..=256 {
                let bm = hz_to_mel(k as f64 * (16_000.0 / 512.0));
                let up = (bm - left) / (center - left);
                let down = (right - bm) / (right - center);
                let v = up.min(down).max(0.0) as f32;
                if v > 0.0 {
                    if start.is_none() {
                        start = Some(k);
                    }
                    weights.push(v);
                } else if start.is_some() {
                    break;
                }
            }
            mel_fb.push((start.unwrap_or(0), weights));
        }

        Self { w: CamppWeights::load(), gemm: select_i8_kernel(), fft, fft_scratch, povey, mel_fb }
    }

    /// Computes Kaldi 80-dim log-mel filterbank features with per-utterance CMN.
    /// Returns `[n_frames * 80]` row-major (`[T, 80]`).
    pub fn fbank(&mut self, pcm_16k: &[f32]) -> (usize, Vec<f32>) {
        if pcm_16k.len() < 400 {
            return (0, Vec::new());
        }
        let n_frames = 1 + (pcm_16k.len() - 400) / 160;
        let mut feats = vec![0.0f32; n_frames * 80];
        let mut time = [0.0f32; 512];
        let mut freq = [Complex32::ZERO; 257];
        let mut power = [0.0f32; 257];
        let mut mean = [0.0f64; 80];

        for i in 0..n_frames {
            let frame = &pcm_16k[i * 160..i * 160 + 400];
            let mut dc = 0.0f64;
            for &s in frame {
                dc += s as f64 * 32_768.0;
            }
            dc /= 400.0;

            let mut prev = frame[0] as f64 * 32_768.0 - dc;
            time[0] = (prev * 0.03) as f32 * self.povey[0];
            for k in 1..400 {
                let cur = frame[k] as f64 * 32_768.0 - dc;
                time[k] = (cur - 0.97 * prev) as f32 * self.povey[k];
                prev = cur;
            }
            time[400..512].fill(0.0);

            let _ = self.fft.process_with_scratch(&mut time, &mut freq, &mut self.fft_scratch);
            for k in 0..257 {
                power[k] = freq[k].norm_sqr();
            }

            let dst = &mut feats[i * 80..(i + 1) * 80];
            for (m, (start, weights)) in self.mel_fb.iter().enumerate() {
                let mut e = 0.0f32;
                for (j, &w) in weights.iter().enumerate() {
                    e += power[start + j] * w;
                }
                let log_e = e.max(f32::EPSILON).ln();
                dst[m] = log_e;
                mean[m] += log_e as f64;
            }
        }

        let inv_t = 1.0 / n_frames as f64;
        for m in 0..80 {
            let mu = (mean[m] * inv_t) as f32;
            for i in 0..n_frames {
                feats[i * 80 + m] -= mu;
            }
        }
        (n_frames, feats)
    }

    /// Runs CAM++ forward on 16 kHz mono audio, returning a `512`-D embedding.
    pub fn embed(&mut self, pcm_16k: &[f32]) -> Option<[f32; EMBED_DIM]> {
        let (t, feats) = self.fbank(pcm_16k);
        if t < 16 {
            return None;
        }
        Some(self.forward_feats(&feats, t))
    }

    /// Runs CAM++ forward on `[t, 80]` Kaldi FBank features.
    pub fn forward_feats(&self, feats: &[f32], t_in: usize) -> [f32; EMBED_DIM] {
        // 1. FCM: [H=80, W=T, C=1] -> [H=10, W=T, C=32]
        // Data layout in FCM: [H, W, C] (C contiguous, W = t_in)
        let mut x = vec![0.0f32; 80 * t_in];
        for ti in 0..t_in {
            for f in 0..80 {
                x[f * t_in + ti] = feats[ti * 80 + f];
            }
        }

        let conv2d = |inp: &[f32],
                      h: usize,
                      ci: usize,
                      layer: &ConvLayer,
                      sh: usize,
                      k3: bool,
                      relu_out: bool|
         -> Vec<f32> {
            let ho = if k3 { (h + 2 - 3) / sh + 1 } else { (h - 1) / sh + 1 };
            let co = layer.mat.rows;
            let k_dim = if k3 { 9 * ci } else { ci };
            let mut cols = vec![0.0f32; ho * t_in * k_dim];
            if k3 {
                for fo in 0..ho {
                    let fi0 = (fo * sh) as isize;
                    for ti in 0..t_in {
                        let dst = &mut cols[(fo * t_in + ti) * k_dim..(fo * t_in + ti + 1) * k_dim];
                        for dh in 0..3isize {
                            let fi = fi0 + dh - 1;
                            if fi < 0 || fi >= h as isize {
                                continue;
                            }
                            let fiu = fi as usize;
                            for dw in 0..3isize {
                                let wi = ti as isize + dw - 1;
                                if wi < 0 || wi >= t_in as isize {
                                    continue;
                                }
                                let src_off = (fiu * t_in + wi as usize) * ci;
                                let dst_off = ((dh as usize) * 3 + dw as usize) * ci;
                                dst[dst_off..dst_off + ci]
                                    .copy_from_slice(&inp[src_off..src_off + ci]);
                            }
                        }
                    }
                }
            } else {
                for fo in 0..ho {
                    let fi = fo * sh;
                    let src_row = &inp[fi * t_in * ci..(fi + 1) * t_in * ci];
                    cols[fo * t_in * ci..(fo + 1) * t_in * ci].copy_from_slice(src_row);
                }
            }
            let mut out = vec![0.0f32; ho * t_in * co];
            (self.gemm)(&layer.mat, &cols, Some(layer.bias), &mut out, ho * t_in, relu_out);
            out
        };

        let add_relu = |a: &mut [f32], b: &[f32]| {
            for (dst, &src) in a.iter_mut().zip(b.iter()) {
                *dst = (*dst + src).max(0.0);
            }
        };

        // conv1: [80, T, 1] -> [80, T, 32]
        let x0 = conv2d(&x, 80, 1, &self.w.fcm[0], 1, true, true);
        // layer1.0 (stride 2 -> H=40)
        let h = conv2d(&x0, 80, 32, &self.w.fcm[1], 2, true, true);
        let mut h = conv2d(&h, 40, 32, &self.w.fcm[2], 1, true, false);
        let sc = conv2d(&x0, 80, 32, &self.w.fcm[3], 2, false, false);
        add_relu(&mut h, &sc);
        let x1 = h;
        // layer1.1 (stride 1 -> H=40)
        let h = conv2d(&x1, 40, 32, &self.w.fcm[4], 1, true, true);
        let mut h = conv2d(&h, 40, 32, &self.w.fcm[5], 1, true, false);
        add_relu(&mut h, &x1);
        let x2 = h;
        // layer2.0 (stride 2 -> H=20)
        let h = conv2d(&x2, 40, 32, &self.w.fcm[6], 2, true, true);
        let mut h = conv2d(&h, 20, 32, &self.w.fcm[7], 1, true, false);
        let sc = conv2d(&x2, 40, 32, &self.w.fcm[8], 2, false, false);
        add_relu(&mut h, &sc);
        let x3 = h;
        // layer2.1 (stride 1 -> H=20)
        let h = conv2d(&x3, 20, 32, &self.w.fcm[9], 1, true, true);
        let mut h = conv2d(&h, 20, 32, &self.w.fcm[10], 1, true, false);
        add_relu(&mut h, &x3);
        let x4 = h;
        // conv2 (stride 2 -> H=10): [10, T, 32]
        let fcm_out = conv2d(&x4, 20, 32, &self.w.fcm[11], 2, true, true);

        // Reshape [H=10, T, C=32] -> [T, 320] matching ONNX [C=32, H=10, T].reshape(320, T)!
        // Note channel ordering: c * 10 + f!
        let mut tdnn_in = vec![0.0f32; t_in * 320];
        for f in 0..10 {
            for ti in 0..t_in {
                let src = &fcm_out[(f * t_in + ti) * 32..(f * t_in + ti + 1) * 32];
                let dst = &mut tdnn_in[ti * 320..(ti + 1) * 320];
                for c in 0..32 {
                    dst[c * 10 + f] = src[c];
                }
            }
        }

        // 2. TDNN (k=5, stride=2, pad=2) + ReLU -> [T_half, 128]
        let t = (t_in + 4 - 5) / 2 + 1;
        let mut tdnn_cols = vec![0.0f32; t * 5 * 320];
        for to in 0..t {
            let dst = &mut tdnn_cols[to * 5 * 320..(to + 1) * 5 * 320];
            for k in 0..5isize {
                let ti = (to * 2) as isize + k - 2;
                if ti >= 0 && ti < t_in as isize {
                    let s = &tdnn_in[ti as usize * 320..(ti as usize + 1) * 320];
                    dst[k as usize * 320..(k as usize + 1) * 320].copy_from_slice(s);
                }
            }
        }
        let mut cur = vec![0.0f32; t * 128];
        (self.gemm)(&self.w.tdnn.mat, &tdnn_cols, Some(self.w.tdnn.bias), &mut cur, t, true);

        // 3. Three CAMDenseTDNNBlocks + TransitLayers
        // Working buffers reused across all 52 layers (zero extra allocations inside the loop).
        let mut xn = vec![0.0f32; t * 1024];
        let mut h_buf = vec![0.0f32; t * 128];
        let mut loc_cols = vec![0.0f32; t * 3 * 128];
        let mut y_buf = vec![0.0f32; t * 32];
        let mut next_buf = vec![0.0f32; t * 1024];

        let mut cur_c = 128usize;
        for (b_idx, block) in self.w.blocks.iter().enumerate() {
            let dil = block.dilation as isize;
            for layer in &block.layers {
                // BN1 -> ReLU
                for ti in 0..t {
                    let src = &cur[ti * cur_c..(ti + 1) * cur_c];
                    let dst = &mut xn[ti * cur_c..(ti + 1) * cur_c];
                    for c in 0..cur_c {
                        dst[c] = (src[c] * layer.bn_s[c] + layer.bn_b[c]).max(0.0);
                    }
                }
                // 1x1 Conv (in_c -> 128) + ReLU
                (self.gemm)(
                    &layer.l1.mat,
                    &xn[..t * cur_c],
                    Some(layer.l1.bias),
                    &mut h_buf,
                    t,
                    true,
                );

                // CAMLayer: linear_local (k=3, dilation=dil, pad=dil, no bias)
                loc_cols.fill(0.0);
                for ti in 0..t {
                    let dst = &mut loc_cols[ti * 384..(ti + 1) * 384];
                    for k in 0..3isize {
                        let si = ti as isize + (k - 1) * dil;
                        if si >= 0 && si < t as isize {
                            let s = &h_buf[si as usize * 128..(si as usize + 1) * 128];
                            dst[k as usize * 128..(k as usize + 1) * 128].copy_from_slice(s);
                        }
                    }
                }
                (self.gemm)(&layer.loc, &loc_cols, None, &mut y_buf, t, false);

                // Global mean + segment avg pool (seg_len=100), evaluated once per segment!
                let mut g_mean = [0.0f32; 128];
                for ti in 0..t {
                    let hf = &h_buf[ti * 128..(ti + 1) * 128];
                    for c in 0..128 {
                        g_mean[c] += hf[c];
                    }
                }
                let inv_t = 1.0 / t as f32;
                for v in &mut g_mean {
                    *v *= inv_t;
                }

                let mut ctx = [0.0f32; 128];
                let mut m64 = [0.0f32; 64];
                let mut m32 = [0.0f32; 32];
                for s0 in (0..t).step_by(100) {
                    let s1 = (s0 + 100).min(t);
                    let mut seg_mean = [0.0f32; 128];
                    for ti in s0..s1 {
                        let hf = &h_buf[ti * 128..(ti + 1) * 128];
                        for c in 0..128 {
                            seg_mean[c] += hf[c];
                        }
                    }
                    let inv_s = 1.0 / (s1 - s0) as f32;
                    for c in 0..128 {
                        ctx[c] = g_mean[c] + seg_mean[c] * inv_s;
                    }
                    (self.gemm)(&layer.cam1.mat, &ctx, Some(layer.cam1.bias), &mut m64, 1, true);
                    (self.gemm)(&layer.cam2.mat, &m64, Some(layer.cam2.bias), &mut m32, 1, false);
                    for v in &mut m32 {
                        *v = 1.0 / (1.0 + (-*v).exp());
                    }
                    for ti in s0..s1 {
                        let yf = &mut y_buf[ti * 32..(ti + 1) * 32];
                        for c in 0..32 {
                            yf[c] *= m32[c];
                        }
                    }
                }

                // Dense concat: [t, cur_c] || [t, 32] -> [t, cur_c + 32]
                let next_c = cur_c + 32;
                for ti in 0..t {
                    let dst = &mut next_buf[ti * next_c..(ti + 1) * next_c];
                    dst[..cur_c].copy_from_slice(&cur[ti * cur_c..(ti + 1) * cur_c]);
                    dst[cur_c..next_c].copy_from_slice(&y_buf[ti * 32..(ti + 1) * 32]);
                }
                cur.resize(t * next_c, 0.0);
                cur.copy_from_slice(&next_buf[..t * next_c]);
                cur_c = next_c;
            }

            // TransitLayer: BN -> ReLU -> 1x1 Conv (+ ReLU after block 2 for out_nonlinear)
            for ti in 0..t {
                let src = &cur[ti * cur_c..(ti + 1) * cur_c];
                let dst = &mut xn[ti * cur_c..(ti + 1) * cur_c];
                for c in 0..cur_c {
                    dst[c] = (src[c] * block.tr_bn_s[c] + block.tr_bn_b[c]).max(0.0);
                }
            }
            let out_c = cur_c / 2;
            cur.resize(t * out_c, 0.0);
            (self.gemm)(
                &block.tr.mat,
                &xn[..t * cur_c],
                Some(block.tr.bias),
                &mut cur,
                t,
                b_idx == 2,
            );
            cur_c = out_c;
        }

        // 4. TSTP pooling: mean + unbiased std (ddof=1, eps=1e-7) over T
        let mut stats = [0.0f32; 1024];
        let inv_t = 1.0 / t as f32;
        for ti in 0..t {
            let row = &cur[ti * 512..(ti + 1) * 512];
            for c in 0..512 {
                stats[c] += row[c];
            }
        }
        for v in &mut stats[..512] {
            *v *= inv_t;
        }
        let inv_dof = 1.0 / (t.saturating_sub(1).max(1)) as f32;
        for ti in 0..t {
            let row = &cur[ti * 512..(ti + 1) * 512];
            for c in 0..512 {
                let d = row[c] - stats[c];
                stats[512 + c] += d * d;
            }
        }
        for c in 0..512 {
            stats[512 + c] = (stats[512 + c] * inv_dof + 1e-7).sqrt();
        }

        // 5. Dense (BN + Sub(mean_vec) fused)
        let mut emb = [0.0f32; EMBED_DIM];
        (self.gemm)(&self.w.dense.mat, &stats, Some(self.w.dense.bias), &mut emb, 1, false);
        emb
    }
}

/// Enrolled multi-prototype speaker voiceprint persisted to `%APPDATA%\Broadtray\voiceprint.bin`.
#[derive(Clone)]
pub struct VoiceProfile {
    pub enabled: bool,
    pub hi_thr: f32,
    pub lo_thr: f32,
    pub centroid: [f32; EMBED_DIM],
    pub prototypes: Vec<[f32; EMBED_DIM]>,
}

impl VoiceProfile {
    /// Builds a calibrated multi-prototype voiceprint from enrolled 16 kHz voiced speech.
    ///
    /// Uses overlapping 2.0 s windows (1.0 s hop) to form an L2-normalized centroid plus up to 4
    /// maximally diverse prototypes (farthest-point sampling), then calibrates verification
    /// thresholds from the speaker's own 1.0 s window consistency.
    pub fn from_enrolled_audio(campp: &mut Campp, voiced_16k: &[f32]) -> Result<Self> {
        let win2 = 2 * SR_16K;
        let hop2 = SR_16K;
        let mut embs_2s = Vec::new();
        if voiced_16k.len() >= win2 {
            let mut pos = 0;
            while pos + win2 <= voiced_16k.len() {
                if let Some(e) = campp.embed(&voiced_16k[pos..pos + win2]) {
                    embs_2s.push(l2_normalize(e));
                }
                pos += hop2;
            }
        } else if let Some(e) = campp.embed(voiced_16k) {
            embs_2s.push(l2_normalize(e));
        }
        if embs_2s.is_empty() {
            return Err("Not enough clear speech to create a voiceprint".into());
        }

        // Global centroid of L2-normalized 2s embeddings
        let mut centroid = [0.0f32; EMBED_DIM];
        for e in &embs_2s {
            for i in 0..EMBED_DIM {
                centroid[i] += e[i];
            }
        }
        let centroid = l2_normalize(centroid);

        // Greedy farthest-point sampling for up to 4 diverse prototypes
        let mut prototypes = Vec::new();
        if embs_2s.len() <= 4 {
            prototypes.extend_from_slice(&embs_2s);
        } else {
            // Seed with embedding closest to centroid
            let first = embs_2s
                .iter()
                .enumerate()
                .max_by(|(_, a), (_, b)| dot512(a, &centroid).total_cmp(&dot512(b, &centroid)))
                .map(|(i, _)| i)
                .unwrap_or(0);
            prototypes.push(embs_2s[first]);
            while prototypes.len() < 4 {
                let mut best_idx = 0;
                let mut lowest_max_sim = f32::INFINITY;
                for (idx, cand) in embs_2s.iter().enumerate() {
                    let max_sim = prototypes
                        .iter()
                        .map(|p| dot512(cand, p))
                        .fold(f32::NEG_INFINITY, f32::max);
                    if max_sim < lowest_max_sim {
                        lowest_max_sim = max_sim;
                        best_idx = idx;
                    }
                }
                prototypes.push(embs_2s[best_idx]);
            }
        }

        // Self-calibrate thresholds on 1.0 s windows from the enrolled speech
        let mut profile = Self { enabled: true, hi_thr: 0.28, lo_thr: 0.14, centroid, prototypes };
        let mut self_scores = Vec::new();
        let win1 = SR_16K;
        let mut pos = 0;
        while pos + win1 <= voiced_16k.len() {
            if let Some(e) = campp.embed(&voiced_16k[pos..pos + win1]) {
                self_scores.push(profile.score(&e));
            }
            pos += win1;
        }
        if self_scores.len() >= 4 {
            self_scores.sort_by(f32::total_cmp);
            let p10 = self_scores[self_scores.len() / 10];
            profile.hi_thr = (p10 - 0.22).clamp(0.24, 0.30);
            profile.lo_thr = (profile.hi_thr - 0.14).clamp(0.10, 0.16);
        }
        Ok(profile)
    }

    /// Combined cosine score against centroid (65%) and best-matching prototype (35%).
    pub fn score(&self, raw_emb: &[f32; EMBED_DIM]) -> f32 {
        let e = l2_normalize(*raw_emb);
        let c_sim = dot512(&e, &self.centroid);
        let p_sim = self.prototypes.iter().map(|p| dot512(&e, p)).fold(c_sim, f32::max);
        0.65 * c_sim + 0.35 * p_sim
    }

    pub fn load() -> Option<Self> {
        let path = profile_path().ok()?;
        let data = fs::read(path).ok()?;
        if data.len() < 16 + EMBED_DIM * 4 || &data[0..4] != b"BTVP" || data[4] != 1 {
            return None;
        }
        let enabled = data[5] != 0;
        let n_protos = data[6] as usize;
        let expected = 16 + (1 + n_protos) * EMBED_DIM * 4;
        if data.len() != expected || n_protos > 8 {
            return None;
        }
        let raw_hi = f32::from_le_bytes(data[8..12].try_into().ok()?);
        let raw_lo = f32::from_le_bytes(data[12..16].try_into().ok()?);
        // Clamp loaded thresholds to keep casual speech / laughs open even on older profiles.
        let hi_thr = raw_hi.clamp(0.24, 0.30);
        let lo_thr = raw_lo.clamp(0.10, (hi_thr - 0.12).max(0.10));
        let mut off = 16;
        let read_vec = |o: &mut usize| -> [f32; EMBED_DIM] {
            let mut v = [0.0f32; EMBED_DIM];
            for slot in &mut v {
                *slot = f32::from_le_bytes(data[*o..*o + 4].try_into().unwrap());
                *o += 4;
            }
            v
        };
        let centroid = read_vec(&mut off);
        let mut prototypes = Vec::with_capacity(n_protos);
        for _ in 0..n_protos {
            prototypes.push(read_vec(&mut off));
        }
        Some(Self { enabled, hi_thr, lo_thr, centroid, prototypes })
    }

    pub fn save(&self) -> io::Result<()> {
        let path = profile_path()?;
        let n_protos = self.prototypes.len().min(8);
        let mut buf = Vec::with_capacity(16 + (1 + n_protos) * EMBED_DIM * 4);
        buf.extend_from_slice(b"BTVP");
        buf.push(1);
        buf.push(u8::from(self.enabled));
        buf.push(n_protos as u8);
        buf.push(0);
        buf.extend_from_slice(&self.hi_thr.to_le_bytes());
        buf.extend_from_slice(&self.lo_thr.to_le_bytes());
        for &v in &self.centroid {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for p in self.prototypes.iter().take(n_protos) {
            for &v in p {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        fs::write(path, buf)
    }

    pub fn delete() -> io::Result<()> {
        match fs::remove_file(profile_path()?) {
            Ok(()) => Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(e),
        }
    }
}

fn profile_path() -> io::Result<PathBuf> {
    let folder = env::var_os("APPDATA").ok_or(io::ErrorKind::NotFound)?;
    let folder = PathBuf::from(folder).join("Broadtray");
    fs::create_dir_all(&folder)?;
    Ok(folder.join("voiceprint.bin"))
}

/// 15-tap linear-phase low-pass FIR decimator (`48 kHz -> 16 kHz`, cutoff ~7.2 kHz).
#[derive(Default)]
pub struct Decimator3x {
    hist: [f32; 15],
}

impl Decimator3x {
    pub fn new() -> Self {
        Self { hist: [0.0; 15] }
    }

    /// Decimates one 48 kHz frame (480 samples) to 16 kHz (160 samples).
    pub fn process(&mut self, in48: &[f32; FRAME], out16: &mut [f32; FRAME_16K]) {
        // Exact symmetric 15-tap Hann-windowed sinc (fc = 7200/48000 = 0.15, sum = 1.0)
        const H: [f32; 15] = [
            0.0, -0.003_284, -0.013_518, -0.018_662, 0.006_872, 0.077_670, 0.172_581, 0.256_682,
            0.172_581, 0.077_670, 0.006_872, -0.018_662, -0.013_518, -0.003_284, 0.0,
        ];
        for i in 0..FRAME_16K {
            // Shift in 3 new samples
            self.hist.copy_within(3..15, 0);
            self.hist[12] = in48[i * 3];
            self.hist[13] = in48[i * 3 + 1];
            self.hist[14] = in48[i * 3 + 2];
            let mut acc = 0.0f32;
            for (&s, &h) in self.hist[1..14].iter().zip(&H[1..14]) {
                acc += s * h;
            }
            out16[i] = acc;
        }
    }
}

/// Returns RMS energy of a 16 kHz frame.
pub fn rms(samples: &[f32]) -> f32 {
    if samples.is_empty() {
        return 0.0;
    }
    let e: f32 = samples.iter().map(|&s| s * s).sum();
    (e / samples.len() as f32).sqrt()
}

/// Returns true if a denoised 16 kHz frame contains active speech energy.
pub fn is_voiced(samples: &[f32]) -> bool {
    rms(samples) >= VAD_RMS_THRESHOLD
}

/// Ring buffer shared between the audio thread (producer) and verifier thread (consumer).
struct SharedRing {
    buf: Vec<f32>,
    write_pos: usize,
    written: usize,
    new_frames: usize,
}

impl SharedRing {
    fn new(cap: usize) -> Self {
        Self { buf: vec![0.0; cap], write_pos: 0, written: 0, new_frames: 0 }
    }

    fn push(&mut self, frame: &[f32; FRAME_16K]) {
        let cap = self.buf.len();
        let end = self.write_pos + FRAME_16K;
        if end <= cap {
            self.buf[self.write_pos..end].copy_from_slice(frame);
        } else {
            let first = cap - self.write_pos;
            self.buf[self.write_pos..cap].copy_from_slice(&frame[..first]);
            self.buf[..FRAME_16K - first].copy_from_slice(&frame[first..]);
        }
        self.write_pos = end % cap;
        self.written = (self.written + FRAME_16K).min(cap);
        self.new_frames += 1;
    }

    fn snapshot_latest(&self, out: &mut Vec<f32>) {
        let cap = self.buf.len();
        let n = self.written;
        out.resize(n, 0.0);
        if n == 0 {
            return;
        }
        let start = (self.write_pos + cap - n) % cap;
        if start + n <= cap {
            out.copy_from_slice(&self.buf[start..start + n]);
        } else {
            let first = cap - start;
            out[..first].copy_from_slice(&self.buf[start..cap]);
            out[first..].copy_from_slice(&self.buf[..n - first]);
        }
    }
}

/// Non-blocking real-time target-speaker voice gate backed by a background CAM++ thread.
///
/// Spawned only while actively streaming with voice filter enabled, and stopped on drop so
/// idle consumes zero threads and zero private heap.
pub struct VoiceGate {
    decimator: Decimator3x,
    target_gain: Arc<AtomicU32>,
    gain: f32,
    stop: Arc<AtomicBool>,
    ring: Arc<(Mutex<SharedRing>, Condvar)>,
    worker: Option<JoinHandle<()>>,
}

impl VoiceGate {
    pub fn start(profile: VoiceProfile) -> Self {
        let target_gain = Arc::new(AtomicU32::new(1.0f32.to_bits()));
        let stop = Arc::new(AtomicBool::new(false));
        let ring = Arc::new((Mutex::new(SharedRing::new(SR_16K * 3 / 2)), Condvar::new()));

        let tg = Arc::clone(&target_gain);
        let st = Arc::clone(&stop);
        let rg = Arc::clone(&ring);

        let worker = thread::Builder::new()
            .name("broadtray-voiceprint".into())
            .spawn(move || verifier_loop(profile, tg, st, rg))
            .ok();

        Self { decimator: Decimator3x::new(), target_gain, gain: 1.0, stop, ring, worker }
    }

    /// Feeds one denoised 48 kHz frame to the background verifier (never blocks) and applies
    /// smooth click-free speaker gating in place.
    pub fn process_frame(&mut self, clean: &mut [f32; FRAME]) {
        let mut pcm16 = [0.0f32; FRAME_16K];
        self.decimator.process(clean, &mut pcm16);

        if let Ok(mut guard) = self.ring.0.try_lock() {
            guard.push(&pcm16);
            if guard.new_frames >= 10 {
                // Every 100 ms wake verifier for fast turn-taking response
                guard.new_frames = 0;
                self.ring.1.notify_one();
            }
        }

        let target = f32::from_bits(self.target_gain.load(Relaxed));
        // Smooth per-sample attack (~12 ms) and release (~45 ms) at 48 kHz
        let alpha_open = 1.0 - (-1.0f32 / (0.012 * 48_000.0)).exp();
        let alpha_close = 1.0 - (-1.0f32 / (0.045 * 48_000.0)).exp();
        for s in clean.iter_mut() {
            let a = if target > self.gain { alpha_open } else { alpha_close };
            self.gain += (target - self.gain) * a;
            *s *= self.gain;
        }
    }
}

impl Drop for VoiceGate {
    fn drop(&mut self) {
        self.stop.store(true, Release);
        self.ring.1.notify_one();
        if let Some(handle) = self.worker.take() {
            let _ = handle.join();
        }
    }
}

/// Extracts the active current utterance tail (`0.35 s .. 0.90 s`) without crossing a
/// `>= 200 ms` silence boundary, preventing a prior speaker's voice from bleeding into a new
/// speaker's turn.
fn active_utterance_window(snap: &[f32]) -> Option<&[f32]> {
    const STEP: usize = 800; // 50 ms chunks
    const MIN_WIN: usize = SR_16K * 35 / 100; // 350 ms minimum voiced speech
    const MAX_WIN: usize = SR_16K * 90 / 100; // 900 ms cap for snappy turn switches

    if snap.len() < MIN_WIN {
        return None;
    }
    // Require active speech in the latest 250 ms tail (0% CPU in silence).
    let tail_len = (SR_16K / 4).min(snap.len());
    if !is_voiced(&snap[snap.len() - tail_len..]) {
        return None;
    }

    // Walk backward from the end of `snap` up to MAX_WIN, stopping at any >= 200 ms silence gap.
    let earliest = snap.len().saturating_sub(MAX_WIN);
    let mut pos = snap.len();
    let mut silent_chunks = 0usize;
    let mut start = earliest;
    while pos >= earliest + STEP {
        pos -= STEP;
        if is_voiced(&snap[pos..pos + STEP]) {
            silent_chunks = 0;
        } else {
            silent_chunks += 1;
            if silent_chunks >= 4 {
                // 200 ms silence gap: start right after this silence!
                start = pos + silent_chunks * STEP;
                break;
            }
        }
    }
    // Trim any leading unvoiced chunks before speech onset
    while start + STEP <= snap.len() && !is_voiced(&snap[start..start + STEP]) {
        start += STEP;
    }
    let win = &snap[start..];
    (win.len() >= MIN_WIN).then_some(win)
}

/// Hysteretic speaker-gate state machine shared by live verification and offline tests.
///
/// Opens quickly on any `>= 350 ms` match (`score >= hi_thr`), holds open cleanly across natural
/// pauses and casual speech/laughs without intermediate "distant room" attenuation, and requires
/// `>= 550 ms` of speech plus [`STRIKES_TO_MUTE`] consecutive low scores (`<= lo_thr`) to break
/// an active speaker lock.
struct GateState {
    gain: f32,
    low_strikes: u32,
}

impl GateState {
    fn new() -> Self {
        Self { gain: 1.0, low_strikes: 0 }
    }

    fn update(
        &mut self,
        score: f32,
        win_len: usize,
        hi_thr: f32,
        lo_thr: f32,
        locked: bool,
    ) -> (f32, bool, bool) {
        if score >= hi_thr {
            self.low_strikes = 0;
            self.gain = 1.0;
            (self.gain, true, false)
        } else if win_len >= MIN_CLOSE_WIN && score <= lo_thr {
            self.low_strikes += 1;
            if !locked || self.low_strikes >= STRIKES_TO_MUTE {
                self.gain = MUTE_GAIN;
                (self.gain, false, true)
            } else {
                // Single anomalous window while locked on: stay at unity gain.
                self.gain = 1.0;
                (self.gain, false, false)
            }
        } else {
            if score > lo_thr {
                self.low_strikes = 0;
            }
            if locked {
                self.gain = 1.0;
            }
            (self.gain, false, false)
        }
    }
}

fn verifier_loop(
    profile: VoiceProfile,
    target_gain: Arc<AtomicU32>,
    stop: Arc<AtomicBool>,
    ring: Arc<(Mutex<SharedRing>, Condvar)>,
) {
    let mut campp = Campp::load();
    let mut snap = Vec::with_capacity(SR_16K * 3 / 2);
    let mut last_target: Option<Instant> = None;
    let mut state = GateState::new();

    while !stop.load(Acquire) {
        {
            let mut guard = ring.0.lock().unwrap();
            let (g, _) = ring.1.wait_timeout(guard, Duration::from_millis(200)).unwrap();
            guard = g;
            if stop.load(Acquire) {
                break;
            }
            guard.snapshot_latest(&mut snap);
        }

        let Some(window) = active_utterance_window(&snap) else {
            continue;
        };

        if let Some(emb) = campp.embed(window) {
            let score = profile.score(&emb);
            let now = Instant::now();
            let locked = last_target.is_some_and(|t| now.duration_since(t) < SPEAKER_HOLD);
            let (gain, refresh, break_lock) =
                state.update(score, window.len(), profile.hi_thr, profile.lo_thr, locked);
            if refresh {
                last_target = Some(now);
            } else if break_lock {
                last_target = None;
            }
            target_gain.store(gain.to_bits(), Relaxed);
        }
    }
}

fn l2_normalize(mut v: [f32; EMBED_DIM]) -> [f32; EMBED_DIM] {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        let inv = 1.0 / norm;
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

fn dot512(a: &[f32; EMBED_DIM], b: &[f32; EMBED_DIM]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}

type GemmI8Fn = fn(&QuantMat, &[f32], Option<&[f32]>, &mut [f32], usize, bool);

#[cfg(target_arch = "x86_64")]
fn select_i8_kernel() -> GemmI8Fn {
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        gemm_i8_avx2_entry
    } else {
        gemm_i8_scalar
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn select_i8_kernel() -> GemmI8Fn {
    gemm_i8_scalar
}

fn gemm_i8_scalar(
    mat: &QuantMat,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    relu: bool,
) {
    let (rows, cols) = (mat.rows, mat.cols);
    for n in 0..batch {
        let xn = &x[n * cols..(n + 1) * cols];
        let on = &mut out[n * rows..(n + 1) * rows];
        for r in 0..rows {
            let wr = &mat.w[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += wr[c] as f32 * xn[c];
            }
            let mut v = sum * mat.scale[r] + bias.map_or(0.0, |b| b[r]);
            if relu && v < 0.0 {
                v = 0.0;
            }
            on[r] = v;
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn gemm_i8_avx2_entry(
    mat: &QuantMat,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    relu: bool,
) {
    // SAFETY: `select_i8_kernel` verified avx2 + fma before returning this fn pointer.
    unsafe { gemm_i8_avx2(mat, x, bias, out, batch, relu) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn hsum256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s1 = _mm_add_ps(lo, hi);
    let sh = _mm_movehdup_ps(s1);
    let s2 = _mm_add_ps(s1, sh);
    _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(sh, s2)))
}

/// 6-batch × 2-row tiled per-channel INT8 GEMM using AVX2+FMA.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gemm_i8_avx2(
    mat: &QuantMat,
    x: &[f32],
    bias: Option<&[f32]>,
    out: &mut [f32],
    batch: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;
    let (rows, cols) = (mat.rows, mat.cols);
    let wp = mat.w.as_ptr();
    let xp = x.as_ptr();
    let mut n = 0usize;
    unsafe {
        while n + 6 <= batch {
            let xs = [
                xp.add(n * cols),
                xp.add((n + 1) * cols),
                xp.add((n + 2) * cols),
                xp.add((n + 3) * cols),
                xp.add((n + 4) * cols),
                xp.add((n + 5) * cols),
            ];
            let mut r = 0usize;
            while r + 2 <= rows {
                let wr0 = wp.add(r * cols);
                let wr1 = wp.add((r + 1) * cols);
                let mut a00 = _mm256_setzero_ps();
                let mut a01 = _mm256_setzero_ps();
                let mut a02 = _mm256_setzero_ps();
                let mut a03 = _mm256_setzero_ps();
                let mut a04 = _mm256_setzero_ps();
                let mut a05 = _mm256_setzero_ps();
                let mut a10 = _mm256_setzero_ps();
                let mut a11 = _mm256_setzero_ps();
                let mut a12 = _mm256_setzero_ps();
                let mut a13 = _mm256_setzero_ps();
                let mut a14 = _mm256_setzero_ps();
                let mut a15 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let wv0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        wr0.add(c).cast(),
                    )));
                    let wv1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                        wr1.add(c).cast(),
                    )));
                    let xv0 = _mm256_loadu_ps(xs[0].add(c));
                    a00 = _mm256_fmadd_ps(wv0, xv0, a00);
                    a10 = _mm256_fmadd_ps(wv1, xv0, a10);
                    let xv1 = _mm256_loadu_ps(xs[1].add(c));
                    a01 = _mm256_fmadd_ps(wv0, xv1, a01);
                    a11 = _mm256_fmadd_ps(wv1, xv1, a11);
                    let xv2 = _mm256_loadu_ps(xs[2].add(c));
                    a02 = _mm256_fmadd_ps(wv0, xv2, a02);
                    a12 = _mm256_fmadd_ps(wv1, xv2, a12);
                    let xv3 = _mm256_loadu_ps(xs[3].add(c));
                    a03 = _mm256_fmadd_ps(wv0, xv3, a03);
                    a13 = _mm256_fmadd_ps(wv1, xv3, a13);
                    let xv4 = _mm256_loadu_ps(xs[4].add(c));
                    a04 = _mm256_fmadd_ps(wv0, xv4, a04);
                    a14 = _mm256_fmadd_ps(wv1, xv4, a14);
                    let xv5 = _mm256_loadu_ps(xs[5].add(c));
                    a05 = _mm256_fmadd_ps(wv0, xv5, a05);
                    a15 = _mm256_fmadd_ps(wv1, xv5, a15);
                    c += 8;
                }
                let mut s0 = [
                    hsum256(a00),
                    hsum256(a01),
                    hsum256(a02),
                    hsum256(a03),
                    hsum256(a04),
                    hsum256(a05),
                ];
                let mut s1 = [
                    hsum256(a10),
                    hsum256(a11),
                    hsum256(a12),
                    hsum256(a13),
                    hsum256(a14),
                    hsum256(a15),
                ];
                for j in c..cols {
                    let wf0 = *wr0.add(j) as f32;
                    let wf1 = *wr1.add(j) as f32;
                    for k in 0..6 {
                        let v = *xs[k].add(j);
                        s0[k] += wf0 * v;
                        s1[k] += wf1 * v;
                    }
                }
                let sc0 = mat.scale[r];
                let sc1 = mat.scale[r + 1];
                let b0 = bias.map_or(0.0, |b| b[r]);
                let b1 = bias.map_or(0.0, |b| b[r + 1]);
                for k in 0..6 {
                    let v0 = s0[k] * sc0 + b0;
                    let v1 = s1[k] * sc1 + b1;
                    out[(n + k) * rows + r] = if relu { v0.max(0.0) } else { v0 };
                    out[(n + k) * rows + r + 1] = if relu { v1.max(0.0) } else { v1 };
                }
                r += 2;
            }
            while r < rows {
                let wr = wp.add(r * cols);
                let sc = mat.scale[r];
                let b = bias.map_or(0.0, |b| b[r]);
                for k in 0..6 {
                    let mut acc = _mm256_setzero_ps();
                    let mut c = 0usize;
                    while c + 8 <= cols {
                        let wv = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            wr.add(c).cast(),
                        )));
                        acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xs[k].add(c)), acc);
                        c += 8;
                    }
                    let mut sum = hsum256(acc);
                    for j in c..cols {
                        sum += *wr.add(j) as f32 * *xs[k].add(j);
                    }
                    let v = sum * sc + b;
                    out[(n + k) * rows + r] = if relu { v.max(0.0) } else { v };
                }
                r += 1;
            }
            n += 6;
        }
        while n < batch {
            let xn = xp.add(n * cols);
            let on = &mut out[n * rows..(n + 1) * rows];
            let mut r = 0usize;
            while r + 4 <= rows {
                let wr0 = wp.add(r * cols);
                let wr1 = wp.add((r + 1) * cols);
                let wr2 = wp.add((r + 2) * cols);
                let wr3 = wp.add((r + 3) * cols);
                let mut a0 = _mm256_setzero_ps();
                let mut a1 = _mm256_setzero_ps();
                let mut a2 = _mm256_setzero_ps();
                let mut a3 = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let xv = _mm256_loadu_ps(xn.add(c));
                    a0 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            wr0.add(c).cast(),
                        ))),
                        xv,
                        a0,
                    );
                    a1 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            wr1.add(c).cast(),
                        ))),
                        xv,
                        a1,
                    );
                    a2 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            wr2.add(c).cast(),
                        ))),
                        xv,
                        a2,
                    );
                    a3 = _mm256_fmadd_ps(
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(
                            wr3.add(c).cast(),
                        ))),
                        xv,
                        a3,
                    );
                    c += 8;
                }
                for (k, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
                    let mut sum = hsum256(acc);
                    let wr = wp.add((r + k) * cols);
                    for j in c..cols {
                        sum += *wr.add(j) as f32 * *xn.add(j);
                    }
                    let v = sum * mat.scale[r + k] + bias.map_or(0.0, |b| b[r + k]);
                    on[r + k] = if relu { v.max(0.0) } else { v };
                }
                r += 4;
            }
            while r < rows {
                let wr = wp.add(r * cols);
                let mut acc = _mm256_setzero_ps();
                let mut c = 0usize;
                while c + 8 <= cols {
                    let wv =
                        _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64(wr.add(c).cast())));
                    acc = _mm256_fmadd_ps(wv, _mm256_loadu_ps(xn.add(c)), acc);
                    c += 8;
                }
                let mut sum = hsum256(acc);
                for j in c..cols {
                    sum += *wr.add(j) as f32 * *xn.add(j);
                }
                let v = sum * mat.scale[r] + bias.map_or(0.0, |b| b[r]);
                on[r] = if relu { v.max(0.0) } else { v };
                r += 1;
            }
            n += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_campp_golden_and_benchmark() {
        let mut campp = Campp::load();
        let mut seed = 777u32;
        let wav16: Vec<f32> = (0..SR_16K)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed as f64 / u32::MAX as f64 - 0.5) * 0.05;
                let t = i as f64 / SR_16K as f64;
                (0.25 * (2.0 * PI * 180.0 * t).sin()
                    + 0.15 * (2.0 * PI * 540.0 * t).sin()
                    + 0.08 * (2.0 * PI * 1400.0 * t).cos()
                    + noise) as f32
            })
            .collect();

        let (t, fb) = campp.fbank(&wav16);
        assert_eq!(t, 98);
        let fb_expected = [2.08079, 1.17913, 0.12711, 0.0082, 0.01508, 0.0155];
        for (i, &e) in fb_expected.iter().enumerate() {
            assert!((fb[i] - e).abs() < 1e-3, "fbank[0,{i}]: got {}, expected {e}", fb[i]);
        }

        let t0 = Instant::now();
        let emb = campp.embed(&wav16).unwrap();
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let norm: f32 = emb.iter().map(|&v| v * v).sum::<f32>().sqrt();
        eprintln!("CAM++ 1.0s pure-Rust INT8: {ms:.2} ms (norm={norm:.5})");

        let expected = [0.00148, -0.44296, 2.5082, -2.39592, 1.55578, -0.32485, 0.25789, -0.72423];
        for (i, &e) in expected.iter().enumerate() {
            assert!((emb[i] - e).abs() < 2e-3, "emb[{i}]: got {}, expected {e}", emb[i]);
        }
        assert!((norm - 24.27746).abs() < 1e-2, "norm={norm}");
    }

    #[test]
    fn avx2_i8_matches_scalar() {
        let w = CamppWeights::load();
        let mat = &w.blocks[0].layers[0].l1.mat;
        let bias = w.blocks[0].layers[0].l1.bias;
        let x: Vec<f32> = (0..7 * mat.cols).map(|i| (i as f32 * 0.07).sin()).collect();
        let mut out_s = vec![0.0f32; 7 * mat.rows];
        let mut out_k = vec![0.0f32; 7 * mat.rows];
        gemm_i8_scalar(mat, &x, Some(bias), &mut out_s, 7, true);
        select_i8_kernel()(mat, &x, Some(bias), &mut out_k, 7, true);
        for i in 0..out_s.len() {
            assert!((out_s[i] - out_k[i]).abs() < 1e-3, "mismatch at {i}");
        }
    }

    #[test]
    fn voiceprofile_roundtrip_and_scoring() {
        let mut c = [0.0f32; EMBED_DIM];
        c[0] = 1.0;
        let mut p1 = [0.0f32; EMBED_DIM];
        p1[0] = 0.8;
        p1[1] = 0.6;
        let prof = VoiceProfile {
            enabled: true,
            hi_thr: 0.36,
            lo_thr: 0.22,
            centroid: c,
            prototypes: vec![c, p1],
        };
        assert!((prof.score(&c) - 1.0).abs() < 1e-5);
        let mut orth = [0.0f32; EMBED_DIM];
        orth[2] = 1.0;
        assert!(prof.score(&orth).abs() < 1e-5);
    }

    #[test]
    fn gate_hysteresis_prevents_one_strike_dips() {
        let mut g = GateState::new();
        let (hi, lo) = (0.28, 0.14);
        // Short window (< 550 ms) with low score must never close an active lock
        let (gain, _, brk) = g.update(0.05, SR_16K * 40 / 100, hi, lo, true);
        assert_eq!(gain, 1.0);
        assert!(!brk);
        // Single long-window dip while locked must stay at 1.0 (1st strike)
        let (gain, _, brk) = g.update(0.05, MIN_CLOSE_WIN, hi, lo, true);
        assert_eq!(gain, 1.0);
        assert!(!brk);
        // Ambiguous middle-band reading resets strikes and stays at 1.0 while locked
        let (gain, _, brk) = g.update(0.20, MIN_CLOSE_WIN, hi, lo, true);
        assert_eq!(gain, 1.0);
        assert!(!brk);
        // Two consecutive low-score readings on >= 550 ms windows break the lock & mute
        let (gain, _, brk) = g.update(0.02, MIN_CLOSE_WIN, hi, lo, true);
        assert_eq!(gain, 1.0);
        assert!(!brk);
        let (gain, _, brk) = g.update(0.01, MIN_CLOSE_WIN, hi, lo, true);
        assert_eq!(gain, MUTE_GAIN);
        assert!(brk);
        // Target speaker match reopens immediately even on a 350 ms window
        let (gain, refresh, _) = g.update(0.35, SR_16K * 35 / 100, hi, lo, false);
        assert_eq!(gain, 1.0);
        assert!(refresh);
    }

    #[test]
    #[ignore = "Offline 9-clip torture harness; run with BROADTRAY_TORTURE_DIR set"]
    fn run_offline_torture_suite() {
        use crate::denoiser::Denoiser;
        let base = PathBuf::from(env::var("BROADTRAY_TORTURE_DIR").expect("BROADTRAY_TORTURE_DIR"));
        let out_base =
            PathBuf::from(env::var("BROADTRAY_TORTURE_OUT").expect("BROADTRAY_TORTURE_OUT"));
        let dir_dp = out_base.join("rust_dpdfnet2");
        let dir_vp = out_base.join("rust_dpdfnet2_campp");
        fs::create_dir_all(&dir_dp).unwrap();
        fs::create_dir_all(&dir_vp).unwrap();

        fn read_wav_f32(path: &std::path::Path) -> Vec<f32> {
            let b = fs::read(path).unwrap();
            assert_eq!(&b[0..4], b"RIFF");
            let mut pos = 12usize;
            let (mut fmt_tag, mut bits) = (1u16, 16u16);
            while pos + 8 <= b.len() {
                let id = &b[pos..pos + 4];
                let sz = u32::from_le_bytes(b[pos + 4..pos + 8].try_into().unwrap()) as usize;
                let data = &b[pos + 8..(pos + 8 + sz).min(b.len())];
                if id == b"fmt " {
                    fmt_tag = u16::from_le_bytes(data[0..2].try_into().unwrap());
                    bits = u16::from_le_bytes(data[14..16].try_into().unwrap());
                } else if id == b"data" {
                    return if fmt_tag == 3 && bits == 32 {
                        data.as_chunks::<4>().0.iter().map(|&c| f32::from_le_bytes(c)).collect()
                    } else {
                        data.as_chunks::<2>()
                            .0
                            .iter()
                            .map(|&c| i16::from_le_bytes(c) as f32 / 32768.0)
                            .collect()
                    };
                }
                pos += 8 + sz + (sz & 1);
            }
            panic!("no data chunk in {}", path.display());
        }

        fn write_wav_f32(path: &std::path::Path, samples: &[f32]) {
            let data_bytes = (samples.len() * 4) as u32;
            let mut out = Vec::with_capacity(44 + data_bytes as usize);
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&(36 + data_bytes).to_le_bytes());
            out.extend_from_slice(b"WAVEfmt ");
            out.extend_from_slice(&16u32.to_le_bytes());
            out.extend_from_slice(&3u16.to_le_bytes()); // IEEE float
            out.extend_from_slice(&1u16.to_le_bytes()); // mono
            out.extend_from_slice(&48_000u32.to_le_bytes());
            out.extend_from_slice(&(48_000u32 * 4).to_le_bytes());
            out.extend_from_slice(&4u16.to_le_bytes());
            out.extend_from_slice(&32u16.to_le_bytes());
            out.extend_from_slice(b"data");
            out.extend_from_slice(&data_bytes.to_le_bytes());
            for &s in samples {
                out.extend_from_slice(&s.to_le_bytes());
            }
            fs::write(path, out).unwrap();
        }

        // 1. Enroll from enroll_target.wav (denoised + decimated, identical to live flow)
        let enroll_raw = read_wav_f32(&base.join("enroll_target.wav"));
        let mut dn_e = Denoiser::load().unwrap();
        let mut dec_e = Decimator3x::new();
        let mut enroll_16k = Vec::new();
        let mut clean = [0.0f32; FRAME];
        let mut pcm16 = [0.0f32; FRAME_16K];
        for chunk in enroll_raw.as_chunks::<FRAME>().0 {
            dn_e.run(chunk, &mut clean).unwrap();
            dec_e.process(&clean, &mut pcm16);
            if is_voiced(&pcm16) {
                enroll_16k.extend_from_slice(&pcm16);
            }
        }
        let mut campp = Campp::load();
        let profile = VoiceProfile::from_enrolled_audio(&mut campp, &enroll_16k).unwrap();
        eprintln!(
            "Enrolled Rust VoiceProfile: voiced={:.2}s, protos={}, hi_thr={:.3}, lo_thr={:.3}",
            enroll_16k.len() as f32 / SR_16K as f32,
            profile.prototypes.len(),
            profile.hi_thr,
            profile.lo_thr
        );

        // 2. Run pure-Rust DPDFNet2 on all 9 clips + DPDFNet2+CAM++ on all 9 clips
        let mut entries: Vec<_> =
            fs::read_dir(base.join("clips")).unwrap().map(|e| e.unwrap().path()).collect();
        entries.sort();

        let mut total_audio_s = 0.0f64;
        let mut total_dp_s = 0.0f64;
        let mut total_vp_s = 0.0f64;

        for path in entries {
            let name = path.file_name().unwrap().to_str().unwrap();
            let wav = read_wav_f32(&path);
            let mut dn = Denoiser::load().unwrap();
            let mut out_dp = Vec::with_capacity(wav.len());
            let mut clean = [0.0f32; FRAME];

            let t0 = Instant::now();
            for chunk in wav.as_chunks::<FRAME>().0 {
                dn.run(chunk, &mut clean).unwrap();
                out_dp.extend_from_slice(&clean);
            }
            let dp_s = t0.elapsed().as_secs_f64();
            let dur_s = out_dp.len() as f64 / 48_000.0;
            total_audio_s += dur_s;
            total_dp_s += dp_s;
            write_wav_f32(&dir_dp.join(name), &out_dp);

            // Causal VoiceGate simulation (exact same logic as verifier_loop + VoiceGate::process_frame)
            let mut dec = Decimator3x::new();
            let mut ring = SharedRing::new(SR_16K * 3 / 2);
            let mut snap = Vec::new();
            let mut out_vp = out_dp.clone();
            let mut state = GateState::new();
            let mut target_gain = 1.0f32;
            let mut gain = 1.0f32;
            let mut last_target_frame: Option<usize> = None;
            let alpha_open = 1.0 - (-1.0f32 / (0.012 * 48_000.0)).exp();
            let alpha_close = 1.0 - (-1.0f32 / (0.045 * 48_000.0)).exp();

            let t1 = Instant::now();
            for (fi, chunk) in out_vp.as_chunks_mut::<FRAME>().0.iter_mut().enumerate() {
                let mut pcm16 = [0.0f32; FRAME_16K];
                dec.process(chunk, &mut pcm16);
                ring.push(&pcm16);
                if (fi + 1) % 10 == 0 {
                    ring.snapshot_latest(&mut snap);
                    if let Some(win) = active_utterance_window(&snap)
                        && let Some(emb) = campp.embed(win)
                    {
                        let sc = profile.score(&emb);
                        let locked = last_target_frame.is_some_and(|lf| fi - lf < 300);
                        let (g, refresh, break_lock) =
                            state.update(sc, win.len(), profile.hi_thr, profile.lo_thr, locked);
                        target_gain = g;
                        if refresh {
                            last_target_frame = Some(fi);
                        } else if break_lock {
                            last_target_frame = None;
                        }
                    }
                }
                for s in chunk.iter_mut() {
                    let a = if target_gain > gain { alpha_open } else { alpha_close };
                    gain += (target_gain - gain) * a;
                    *s *= gain;
                }
            }
            let vp_s = t1.elapsed().as_secs_f64();
            total_vp_s += vp_s;
            write_wav_f32(&dir_vp.join(name), &out_vp);
            eprintln!("  {name:28}: DP_RTF={:.4}, VP_RTF={:.4}", dp_s / dur_s, vp_s / dur_s);
        }
        eprintln!(
            "OVERALL pure-Rust: DP_RTF={:.4}, VP_extra_RTF={:.4}, combined_RTF={:.4}",
            total_dp_s / total_audio_s,
            total_vp_s / total_audio_s,
            (total_dp_s + total_vp_s) / total_audio_s
        );
    }
}
