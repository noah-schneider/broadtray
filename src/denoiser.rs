//! Pure-Rust DPDFNet2-48kHz-HR neural denoiser running on the CPU with zero GPU usage.
//!
//! Model weights (FP16 matrices + FP32 biases/norms from Ceva-IP's Apache-2.0 `dpdfnet2_48khz_hr`)
//! are embedded directly in the read-only `.rdata` section so they consume zero private heap
//! memory, and inference uses runtime-dispatched AVX2+FMA+F16C kernels with a scalar fallback.

use std::{f64::consts::PI, sync::Arc};

use realfft::{ComplexToReal, RealFftPlanner, RealToComplex, num_complex::Complex32};

use crate::Result;

pub const SAMPLE_RATE: u32 = 48_000;

/// Mono samples per [`Denoiser::run`]: 10 ms hop at 48 kHz.
pub const FRAME: usize = 480;

const FFT: usize = 960;
const BINS: usize = FFT / 2 + 1; // 481
const NB_DF: usize = 96;
const DF_ORDER: usize = 5;
const C: usize = 64;
const H: usize = 256;
const WNORM: f32 = 1.0 / FFT as f32;

// Packed DPDFNet2-48kHz-HR weights: 16-byte header + 2,560,292 f16 + 21,836 f32.
const WEIGHTS_LEN: usize = 5_207_944;
const HEADER_LEN: usize = 16;
const N_F16: usize = 2_560_292;
const N_F32: usize = 21_836;

#[repr(C, align(16))]
struct AlignedWeights([u8; WEIGHTS_LEN]);

static WEIGHTS_BYTES: AlignedWeights =
    AlignedWeights(*include_bytes!("../assets/dpdfnet2_weights.bin"));

// F16 weight offsets (in u16 elements)
const F16_ERB_CONV0_W: usize = 0;
const F16_ERB_CONV1_DW: usize = 576;
const F16_ERB_CONV1_PW: usize = 768;
const F16_ERB_CONV2_DW: usize = 4_864;
const F16_ERB_CONV2_PW: usize = 5_056;
const F16_ERB_CONV3_DW: usize = 9_152;
const F16_ERB_CONV3_PW: usize = 9_344;
const F16_DF_CONV0_W0: usize = 13_440;
const F16_DF_CONV0_W1: usize = 13_728;
const F16_DF_CONV0_PW: usize = 14_016;
const F16_DF_CONV1_DW: usize = 18_112;
const F16_DF_CONV1_PW: usize = 18_304;
const F16_DPRNN_ERB_0: usize = 22_400;
const F16_DPRNN_ERB_1: usize = 108_416;
const F16_DPRNN_DF_0: usize = 194_432;
const F16_DPRNN_DF_1: usize = 280_448;
const F16_ERB_FC_EMB_W: usize = 366_464;
const F16_DF_FC_EMB_W: usize = 407_424;
const F16_ENC_GRU_IN_W: usize = 456_576;
const F16_ENC_GRU_W_IH: usize = 472_960;
const F16_ENC_GRU_W_HH: usize = 669_568;
const F16_ENC_GRU_OUT_W: usize = 866_176;
const F16_ERB_GRU_IN_W: usize = 874_368;
const F16_ERB_GRU0_W_IH: usize = 882_560;
const F16_ERB_GRU0_W_HH: usize = 1_079_168;
const F16_ERB_GRU1_W_IH: usize = 1_275_776;
const F16_ERB_GRU1_W_HH: usize = 1_472_384;
const F16_ERB_GRU_OUT_W: usize = 1_668_992;
const F16_DEC_ERB_FC_W: usize = 1_677_184;
const F16_CONV3P_W: usize = 1_718_144;
const F16_CONVT3_DW: usize = 1_718_208;
const F16_CONVT3_PW: usize = 1_718_592;
const F16_CONV2P_W: usize = 1_722_688;
const F16_CONVT2_DW: usize = 1_722_752;
const F16_CONVT2_PW: usize = 1_723_136;
const F16_CONV1P_W: usize = 1_727_232;
const F16_CONVT1_DW: usize = 1_727_296;
const F16_CONVT1_PW: usize = 1_727_872;
const F16_CONV0P_W: usize = 1_731_968;
const F16_CONV0_OUT_W: usize = 1_732_032;
const F16_DF_GRU_IN_W: usize = 1_732_224;
const F16_DF_GRU0_W_IH: usize = 1_748_608;
const F16_DF_GRU0_W_HH: usize = 1_945_216;
const F16_DF_GRU1_W_IH: usize = 2_141_824;
const F16_DF_GRU1_W_HH: usize = 2_338_432;
const F16_DF_SKIP_W: usize = 2_535_040;
const F16_DF_CONVP_DW: usize = 2_543_232;
const F16_DF_CONVP_PW: usize = 2_544_832;
const F16_DF_OUT_W: usize = 2_544_932;

// F32 offsets (in f32 elements)
const F32_ERB_NORM_INIT: usize = 0;
const F32_SPEC_NORM_INIT: usize = 481;
const F32_ERB_CONV0_B: usize = 577;
const F32_ERB_CONV1_B: usize = 641;
const F32_ERB_CONV2_B: usize = 705;
const F32_ERB_CONV3_B: usize = 769;
const F32_DF_CONV0_B: usize = 833;
const F32_DF_CONV1_B: usize = 897;
const F32_DPRNN_ERB_0: usize = 961;
const F32_DPRNN_ERB_1: usize = 2_497;
const F32_DPRNN_DF_0: usize = 4_033;
const F32_DPRNN_DF_1: usize = 5_569;
const F32_ERB_FC_EMB_B: usize = 7_105;
const F32_DF_FC_EMB_B: usize = 7_617;
const F32_ENC_GRU_IN_B: usize = 8_129;
const F32_ENC_GRU_B_IH: usize = 8_385;
const F32_ENC_GRU_B_HH: usize = 9_153;
const F32_ENC_GRU_OUT_B: usize = 9_921;
const F32_ERB_GRU_IN_B: usize = 10_433;
const F32_ERB_GRU0_B_IH: usize = 10_689;
const F32_ERB_GRU0_B_HH: usize = 11_457;
const F32_ERB_GRU1_B_IH: usize = 12_225;
const F32_ERB_GRU1_B_HH: usize = 12_993;
const F32_ERB_GRU_OUT_B: usize = 13_761;
const F32_DEC_ERB_FC_B: usize = 14_273;
const F32_CONV3P_B: usize = 16_833;
const F32_CONVT3_B: usize = 16_897;
const F32_CONV2P_B: usize = 16_961;
const F32_CONVT2_B: usize = 17_025;
const F32_CONV1P_B: usize = 17_089;
const F32_CONVT1_B: usize = 17_153;
const F32_CONV0P_B: usize = 17_217;
const F32_CONV0_OUT_B: usize = 17_281;
const F32_DF_GRU_IN_B: usize = 17_282;
const F32_DF_GRU0_B_IH: usize = 17_538;
const F32_DF_GRU0_B_HH: usize = 18_306;
const F32_DF_GRU1_B_IH: usize = 19_074;
const F32_DF_GRU1_B_HH: usize = 19_842;
const F32_DF_SKIP_B: usize = 20_610;
const F32_DF_CONVP_B: usize = 20_866;
const F32_DF_OUT_B: usize = 20_876;

/// Zero-copy views into the embedded `.rdata` weight table.
struct Weights {
    f16: &'static [u16],
    f32: &'static [f32],
}

impl Weights {
    fn get() -> Self {
        let raw = &WEIGHTS_BYTES.0;
        debug_assert_eq!(&raw[0..4], b"DP2W");
        let f16_bytes = N_F16 * 2;
        let f32_offset = HEADER_LEN + f16_bytes;
        debug_assert_eq!(f32_offset + N_F32 * 4, WEIGHTS_LEN);
        // SAFETY: `WEIGHTS_BYTES` is 16-byte aligned and static, `HEADER_LEN` is 16,
        // `f16_bytes` is a multiple of 4, and x86_64/Windows is little-endian.
        unsafe {
            let f16 = std::slice::from_raw_parts(raw.as_ptr().add(HEADER_LEN).cast::<u16>(), N_F16);
            let f32 = std::slice::from_raw_parts(raw.as_ptr().add(f32_offset).cast::<f32>(), N_F32);
            Self { f16, f32 }
        }
    }

    #[inline]
    fn w(&self, off: usize, len: usize) -> &'static [u16] {
        &self.f16[off..off + len]
    }

    #[inline]
    fn b(&self, off: usize, len: usize) -> &'static [f32] {
        &self.f32[off..off + len]
    }
}

/// Pure-Rust DPDFNet2-48kHz-HR denoiser on the CPU.
pub struct Denoiser {
    weights: Weights,
    dot: DotFn,
    matvec: MatvecFn,
    gemm: GemmFn,

    // STFT / ISTFT
    fft_fwd: Arc<dyn RealToComplex<f32>>,
    fft_inv: Arc<dyn ComplexToReal<f32>>,
    window: [f32; FFT],
    analysis_mem: [f32; FRAME],
    synthesis_mem: [f32; FRAME],
    fft_time: [f32; FFT],
    fft_freq: [Complex32; BINS],
    fft_scratch_fwd: Vec<Complex32>,
    fft_scratch_inv: Vec<Complex32>,

    // Feature running normalizers
    erb_mu: [f32; BINS],
    spec_s: [f32; NB_DF],

    // Temporal conv & lookahead ring buffers
    erb_hist: [[f32; BINS]; 3],
    df_hist: [[[f32; NB_DF]; 2]; 3],
    c0_hist: [[f32; NB_DF * C]; DF_ORDER],
    mask_spec_buf: [[Complex32; BINS]; 3],
    df_coefs_buf: [[Complex32; DF_ORDER * NB_DF]; 3],
    df_spec_buf: [[Complex32; BINS]; DF_ORDER],

    // Recurrent states
    h_dprnn_erb: [[f32; 40 * C]; 2],
    h_dprnn_df: [[f32; 48 * C]; 2],
    h_enc: [f32; H],
    h_erb0: [f32; H],
    h_erb1: [f32; H],
    h_df0: [f32; H],
    h_df1: [f32; H],

    // Pre-allocated scratch buffers (zero heap allocations in `run`)
    e0: [f32; 480 * C],
    e1: [f32; 160 * C],
    e2: [f32; 80 * C],
    e3: [f32; 40 * C],
    e3_dp: [f32; 40 * C],
    df0: [f32; 96 * C],
    c0: [f32; 96 * C],
    c1: [f32; 48 * C],
    tmp480: [f32; 480 * C],
    d480: [f32; 480 * C],
    d160: [f32; 160 * C],
    d80: [f32; 80 * C],
    d40: [f32; 40 * C],
    dp_intra: [f32; 48 * 2 * C],
    dp_wx_fwd: [f32; 48 * 3 * C],
    dp_wx_bwd: [f32; 48 * 3 * C],
    dp_proj: [f32; 48 * C],
    cp_pre: [f32; 96 * 10],
    cp: [f32; 96 * 10],
    spec_out: [Complex32; BINS],
}

impl Denoiser {
    pub fn load() -> Result<Box<Self>> {
        let weights = Weights::get();
        let mut planner = RealFftPlanner::<f32>::new();
        let fft_fwd = planner.plan_fft_forward(FFT);
        let fft_inv = planner.plan_fft_inverse(FFT);
        let fft_scratch_fwd = fft_fwd.make_scratch_vec();
        let fft_scratch_inv = fft_inv.make_scratch_vec();

        // Vorbis window: sin(pi/2 * sin^2(pi*(i+0.5)/N))
        let mut window = [0.0f32; FFT];
        for (i, w) in window.iter_mut().enumerate() {
            let s = (0.5 * PI * (i as f64 + 0.5) / (FFT as f64 / 2.0)).sin();
            *w = (0.5 * PI * s * s).sin() as f32;
        }

        let mut erb_mu = [0.0f32; BINS];
        erb_mu.copy_from_slice(weights.b(F32_ERB_NORM_INIT, BINS));
        let mut spec_s = [0.0f32; NB_DF];
        spec_s.copy_from_slice(weights.b(F32_SPEC_NORM_INIT, NB_DF));

        let (dot, matvec, gemm) = select_kernels();

        Ok(Box::new(Self {
            weights,
            dot,
            matvec,
            gemm,
            fft_fwd,
            fft_inv,
            window,
            analysis_mem: [0.0; FRAME],
            synthesis_mem: [0.0; FRAME],
            fft_time: [0.0; FFT],
            fft_freq: [Complex32::ZERO; BINS],
            fft_scratch_fwd,
            fft_scratch_inv,
            erb_mu,
            spec_s,
            erb_hist: [[0.0; BINS]; 3],
            df_hist: [[[0.0; NB_DF]; 2]; 3],
            c0_hist: [[0.0; NB_DF * C]; DF_ORDER],
            mask_spec_buf: [[Complex32::ZERO; BINS]; 3],
            df_coefs_buf: [[Complex32::ZERO; DF_ORDER * NB_DF]; 3],
            df_spec_buf: [[Complex32::ZERO; BINS]; DF_ORDER],
            h_dprnn_erb: [[0.0; 40 * C]; 2],
            h_dprnn_df: [[0.0; 48 * C]; 2],
            h_enc: [0.0; H],
            h_erb0: [0.0; H],
            h_erb1: [0.0; H],
            h_df0: [f32::default(); H],
            h_df1: [0.0; H],
            e0: [0.0; 480 * C],
            e1: [0.0; 160 * C],
            e2: [0.0; 80 * C],
            e3: [0.0; 40 * C],
            e3_dp: [0.0; 40 * C],
            df0: [0.0; 96 * C],
            c0: [0.0; 96 * C],
            c1: [0.0; 48 * C],
            tmp480: [0.0; 480 * C],
            d480: [0.0; 480 * C],
            d160: [0.0; 160 * C],
            d80: [0.0; 80 * C],
            d40: [0.0; 40 * C],
            dp_intra: [0.0; 48 * 2 * C],
            dp_wx_fwd: [0.0; 48 * 3 * C],
            dp_wx_bwd: [0.0; 48 * 3 * C],
            dp_proj: [0.0; 48 * C],
            cp_pre: [0.0; 96 * 10],
            cp: [0.0; 96 * 10],
            spec_out: [Complex32::ZERO; BINS],
        }))
    }

    /// Removes noise from one 10 ms frame (`FRAME` = 480 samples).
    pub fn run(&mut self, noisy: &[f32; FRAME], clean: &mut [f32; FRAME]) -> Result<()> {
        // 1. Causal STFT analysis (960-pt Vorbis window, 480-sample hop)
        for (i, &sample) in noisy.iter().enumerate() {
            self.fft_time[i] = self.analysis_mem[i] * self.window[i];
            self.fft_time[FRAME + i] = sample * self.window[FRAME + i];
        }
        self.analysis_mem.copy_from_slice(noisy);
        self.fft_fwd
            .process_with_scratch(&mut self.fft_time, &mut self.fft_freq, &mut self.fft_scratch_fwd)
            .map_err(|e| format!("FFT error: {e}"))?;

        let mut sp = [Complex32::ZERO; BINS];
        for (dst, &src) in sp.iter_mut().zip(self.fft_freq.iter()) {
            *dst = src * WNORM;
        }

        // 2. MagNorm48 (all 481 bins) & SpecNorm48 (low 96 bins)
        self.erb_hist.rotate_left(1);
        for (k, &val) in sp.iter().enumerate() {
            let mag = val.norm();
            let db = 10.0 * (mag + 1e-10).log10();
            let mu = 0.98 * self.erb_mu[k] + 0.02 * db;
            self.erb_mu[k] = mu;
            self.erb_hist[2][k] = (db - mu) * 0.025;
        }
        self.df_hist.rotate_left(1);
        for (k, &val) in sp[..NB_DF].iter().enumerate() {
            let abs = val.norm();
            let s = 0.98 * self.spec_s[k] + 0.02 * abs;
            self.spec_s[k] = s;
            let inv = 1.0 / (s + 1e-12).sqrt();
            self.df_hist[2][0][k] = val.re * inv;
            self.df_hist[2][1][k] = val.im * inv;
        }

        // 3. Encoder: ERB conv stack (480 -> 160 -> 80 -> 40)
        {
            let w0 = self.weights.w(F16_ERB_CONV0_W, C * 9);
            let b0 = self.weights.b(F32_ERB_CONV0_B, C);
            let mut patches = [0.0f32; 480 * 9];
            for f in 0..480 {
                let p = &mut patches[f * 9..(f + 1) * 9];
                for t in 0..3 {
                    p[t * 3] = if f > 0 { self.erb_hist[t][f - 1] } else { 0.0 };
                    p[t * 3 + 1] = self.erb_hist[t][f];
                    p[t * 3 + 2] = if f + 1 < 480 { self.erb_hist[t][f + 1] } else { 0.0 };
                }
            }
            (self.gemm)(w0, &patches, b0, &mut self.e0, 480, C, 9, true);
        }
        conv_dw_pw_relu(
            &self.e0,
            480,
            3,
            self.weights.w(F16_ERB_CONV1_DW, C * 3),
            self.weights.w(F16_ERB_CONV1_PW, C * C),
            self.weights.b(F32_ERB_CONV1_B, C),
            &mut self.tmp480[..160 * C],
            &mut self.e1,
            self.gemm,
        );
        conv_dw_pw_relu(
            &self.e1,
            160,
            2,
            self.weights.w(F16_ERB_CONV2_DW, C * 3),
            self.weights.w(F16_ERB_CONV2_PW, C * C),
            self.weights.b(F32_ERB_CONV2_B, C),
            &mut self.tmp480[..80 * C],
            &mut self.e2,
            self.gemm,
        );
        conv_dw_pw_relu(
            &self.e2,
            80,
            2,
            self.weights.w(F16_ERB_CONV3_DW, C * 3),
            self.weights.w(F16_ERB_CONV3_PW, C * C),
            self.weights.b(F32_ERB_CONV3_B, C),
            &mut self.tmp480[..40 * C],
            &mut self.e3,
            self.gemm,
        );

        self.e3_dp.copy_from_slice(&self.e3);
        self.run_dprnn(40, true, F16_DPRNN_ERB_0, F32_DPRNN_ERB_0, 0);
        self.run_dprnn(40, true, F16_DPRNN_ERB_1, F32_DPRNN_ERB_1, 1);

        // 4. Encoder: DF conv stack (96 -> 48) + DPRNN
        {
            let w0 = self.weights.w(F16_DF_CONV0_W0, 32 * 9);
            let w1 = self.weights.w(F16_DF_CONV0_W1, 32 * 9);
            let zero32 = [0.0f32; 32];
            for f in 0..NB_DF {
                let mut p0 = [0.0f32; 9];
                let mut p1 = [0.0f32; 9];
                for t in 0..3 {
                    p0[t * 3] = if f > 0 { self.df_hist[t][0][f - 1] } else { 0.0 };
                    p0[t * 3 + 1] = self.df_hist[t][0][f];
                    p0[t * 3 + 2] = if f + 1 < NB_DF { self.df_hist[t][0][f + 1] } else { 0.0 };
                    p1[t * 3] = if f > 0 { self.df_hist[t][1][f - 1] } else { 0.0 };
                    p1[t * 3 + 1] = self.df_hist[t][1][f];
                    p1[t * 3 + 2] = if f + 1 < NB_DF { self.df_hist[t][1][f + 1] } else { 0.0 };
                }
                let dst = &mut self.df0[f * C..(f + 1) * C];
                (self.matvec)(w0, &p0, &zero32, &mut dst[..32]);
                (self.matvec)(w1, &p1, &zero32, &mut dst[32..64]);
            }
            (self.gemm)(
                self.weights.w(F16_DF_CONV0_PW, C * C),
                &self.df0,
                self.weights.b(F32_DF_CONV0_B, C),
                &mut self.c0,
                NB_DF,
                C,
                C,
                true,
            );
        }
        conv_dw_pw_relu(
            &self.c0,
            NB_DF,
            2,
            self.weights.w(F16_DF_CONV1_DW, C * 3),
            self.weights.w(F16_DF_CONV1_PW, C * C),
            self.weights.b(F32_DF_CONV1_B, C),
            &mut self.tmp480[..48 * C],
            &mut self.c1,
            self.gemm,
        );
        self.run_dprnn(48, false, F16_DPRNN_DF_0, F32_DPRNN_DF_0, 0);
        self.run_dprnn(48, false, F16_DPRNN_DF_1, F32_DPRNN_DF_1, 1);

        // 5. Encoder combine (Concat 512 + 512 = 1024) + emb_gru
        let mut comb = [0.0f32; 1024];
        grouped_linear_relu(
            &self.e3_dp,
            self.weights.w(F16_ERB_FC_EMB_W, 32 * 16 * 80),
            self.weights.b(F32_ERB_FC_EMB_B, 512),
            &mut comb[..512],
            32,
            80,
            16,
            true,
            self.matvec,
        );
        grouped_linear_relu(
            &self.c1,
            self.weights.w(F16_DF_FC_EMB_W, 32 * 16 * 96),
            self.weights.b(F32_DF_FC_EMB_B, 512),
            &mut comb[512..],
            32,
            96,
            16,
            true,
            self.matvec,
        );
        let mut x256 = [0.0f32; H];
        grouped_linear_relu(
            &comb,
            self.weights.w(F16_ENC_GRU_IN_W, 16 * 16 * 64),
            self.weights.b(F32_ENC_GRU_IN_B, H),
            &mut x256,
            16,
            64,
            16,
            true,
            self.matvec,
        );
        gru_cell_pt::<H>(
            &x256,
            &mut self.h_enc,
            self.weights.w(F16_ENC_GRU_W_IH, 3 * H * H),
            self.weights.b(F32_ENC_GRU_B_IH, 3 * H),
            self.weights.w(F16_ENC_GRU_W_HH, 3 * H * H),
            self.weights.b(F32_ENC_GRU_B_HH, 3 * H),
            self.matvec,
        );
        let mut emb = [0.0f32; 512];
        grouped_linear_relu(
            &self.h_enc,
            self.weights.w(F16_ENC_GRU_OUT_W, 16 * 32 * 16),
            self.weights.b(F32_ENC_GRU_OUT_B, 512),
            &mut emb,
            16,
            16,
            32,
            true,
            self.matvec,
        );

        // 6. ERB decoder (40 -> 80 -> 160 -> 480 -> 481 mask)
        grouped_linear_relu(
            &emb,
            self.weights.w(F16_ERB_GRU_IN_W, 16 * 16 * 32),
            self.weights.b(F32_ERB_GRU_IN_B, H),
            &mut x256,
            16,
            32,
            16,
            true,
            self.matvec,
        );
        gru_cell_pt::<H>(
            &x256,
            &mut self.h_erb0,
            self.weights.w(F16_ERB_GRU0_W_IH, 3 * H * H),
            self.weights.b(F32_ERB_GRU0_B_IH, 3 * H),
            self.weights.w(F16_ERB_GRU0_W_HH, 3 * H * H),
            self.weights.b(F32_ERB_GRU0_B_HH, 3 * H),
            self.matvec,
        );
        gru_cell_pt::<H>(
            &self.h_erb0,
            &mut self.h_erb1,
            self.weights.w(F16_ERB_GRU1_W_IH, 3 * H * H),
            self.weights.b(F32_ERB_GRU1_B_IH, 3 * H),
            self.weights.w(F16_ERB_GRU1_W_HH, 3 * H * H),
            self.weights.b(F32_ERB_GRU1_B_HH, 3 * H),
            self.matvec,
        );
        let mut d_emb = [0.0f32; 512];
        grouped_linear_relu(
            &self.h_erb1,
            self.weights.w(F16_ERB_GRU_OUT_W, 16 * 32 * 16),
            self.weights.b(F32_ERB_GRU_OUT_B, 512),
            &mut d_emb,
            16,
            16,
            32,
            true,
            self.matvec,
        );
        grouped_linear_relu(
            &d_emb,
            self.weights.w(F16_DEC_ERB_FC_W, 32 * 80 * 16),
            self.weights.b(F32_DEC_ERB_FC_B, 40 * C),
            &mut self.d40,
            32,
            16,
            80,
            true,
            self.matvec,
        );

        add_skip_dw_relu(
            &mut self.d40,
            &self.e3,
            40,
            self.weights.w(F16_CONV3P_W, C),
            self.weights.b(F32_CONV3P_B, C),
        );
        subpixel_upsample(
            &self.d40,
            40,
            2,
            self.weights.w(F16_CONVT3_DW, 2 * C * 3),
            self.weights.w(F16_CONVT3_PW, C * C),
            self.weights.b(F32_CONVT3_B, C),
            &mut self.tmp480[..80 * C],
            &mut self.d80,
            self.gemm,
        );
        add_skip_dw_relu(
            &mut self.d80,
            &self.e2,
            80,
            self.weights.w(F16_CONV2P_W, C),
            self.weights.b(F32_CONV2P_B, C),
        );
        subpixel_upsample(
            &self.d80,
            80,
            2,
            self.weights.w(F16_CONVT2_DW, 2 * C * 3),
            self.weights.w(F16_CONVT2_PW, C * C),
            self.weights.b(F32_CONVT2_B, C),
            &mut self.tmp480[..160 * C],
            &mut self.d160,
            self.gemm,
        );
        add_skip_dw_relu(
            &mut self.d160,
            &self.e1,
            160,
            self.weights.w(F16_CONV1P_W, C),
            self.weights.b(F32_CONV1P_B, C),
        );
        subpixel_upsample(
            &self.d160,
            160,
            3,
            self.weights.w(F16_CONVT1_DW, 3 * C * 3),
            self.weights.w(F16_CONVT1_PW, C * C),
            self.weights.b(F32_CONVT1_B, C),
            &mut self.tmp480,
            &mut self.d480,
            self.gemm,
        );
        add_skip_dw_relu(
            &mut self.d480,
            &self.e0,
            480,
            self.weights.w(F16_CONV0P_W, C),
            self.weights.b(F32_CONV0P_B, C),
        );

        let mut m481 = [0.0f32; BINS];
        {
            let w_out = self.weights.w(F16_CONV0_OUT_W, 3 * C);
            let w0 = &w_out[0..C];
            let w1 = &w_out[C..2 * C];
            let w2 = &w_out[2 * C..3 * C];
            let b_out = self.weights.b(F32_CONV0_OUT_B, 1)[0];
            for (f, slot) in m481[..480].iter_mut().enumerate() {
                let mut s = b_out + (self.dot)(w1, &self.d480[f * C..(f + 1) * C]);
                if f > 0 {
                    s += (self.dot)(w0, &self.d480[(f - 1) * C..f * C]);
                }
                if f + 1 < 480 {
                    s += (self.dot)(w2, &self.d480[(f + 1) * C..(f + 2) * C]);
                }
                *slot = sigmoid(s);
            }
            m481[480] = m481[478]; // reflect pad (0, 1)
        }

        // 7. DF decoder (5-tap complex FIR filter on low 96 bins)
        self.c0_hist.rotate_left(1);
        self.c0_hist[DF_ORDER - 1].copy_from_slice(&self.c0);

        grouped_linear_relu(
            &emb,
            self.weights.w(F16_DF_GRU_IN_W, 8 * 32 * 64),
            self.weights.b(F32_DF_GRU_IN_B, H),
            &mut x256,
            8,
            64,
            32,
            true,
            self.matvec,
        );
        gru_cell_pt::<H>(
            &x256,
            &mut self.h_df0,
            self.weights.w(F16_DF_GRU0_W_IH, 3 * H * H),
            self.weights.b(F32_DF_GRU0_B_IH, 3 * H),
            self.weights.w(F16_DF_GRU0_W_HH, 3 * H * H),
            self.weights.b(F32_DF_GRU0_B_HH, 3 * H),
            self.matvec,
        );
        gru_cell_pt::<H>(
            &self.h_df0,
            &mut self.h_df1,
            self.weights.w(F16_DF_GRU1_W_IH, 3 * H * H),
            self.weights.b(F32_DF_GRU1_B_IH, 3 * H),
            self.weights.w(F16_DF_GRU1_W_HH, 3 * H * H),
            self.weights.b(F32_DF_GRU1_B_HH, 3 * H),
            self.matvec,
        );
        let mut df_h = [0.0f32; H];
        grouped_linear_relu(
            &emb,
            self.weights.w(F16_DF_SKIP_W, 16 * 16 * 32),
            self.weights.b(F32_DF_SKIP_B, H),
            &mut df_h,
            16,
            32,
            16,
            false,
            self.matvec,
        );
        for (dst, &src) in df_h.iter_mut().zip(self.h_df1.iter()) {
            *dst += src;
        }

        // df_convp: [5, 10, 32] over c0_hist[5][96][64]
        self.cp_pre.fill(0.0);
        let wcp_dw = self.weights.w(F16_DF_CONVP_DW, 5 * 10 * 32);
        for kt in 0..DF_ORDER {
            let w0 = &wcp_dw[kt * 320..kt * 320 + 160];
            let w1 = &wcp_dw[kt * 320 + 160..kt * 320 + 320];
            let hist_kt = &self.c0_hist[kt];
            for f in 0..NB_DF {
                let x0 = &hist_kt[f * C..f * C + 32];
                let x1 = &hist_kt[f * C + 32..(f + 1) * C];
                let dst = &mut self.cp_pre[f * 10..(f + 1) * 10];
                for o in 0..5 {
                    dst[o] += (self.dot)(&w0[o * 32..(o + 1) * 32], x0);
                    dst[5 + o] += (self.dot)(&w1[o * 32..(o + 1) * 32], x1);
                }
            }
        }
        (self.gemm)(
            self.weights.w(F16_DF_CONVP_PW, 10 * 10),
            &self.cp_pre,
            self.weights.b(F32_DF_CONVP_B, 10),
            &mut self.cp,
            NB_DF,
            10,
            10,
            true,
        );

        let mut df_out = [0.0f32; NB_DF * 10];
        grouped_linear_relu(
            &df_h,
            self.weights.w(F16_DF_OUT_W, 16 * 60 * 16),
            self.weights.b(F32_DF_OUT_B, NB_DF * 10),
            &mut df_out,
            16,
            16,
            60,
            false,
            self.matvec,
        );

        // 8. Causal lookahead buffers (2-frame mask delay + 2-frame DF delay = 40 ms)
        self.mask_spec_buf.rotate_left(1);
        self.mask_spec_buf[2] = sp;

        self.df_spec_buf.rotate_left(1);
        for (k, &gain) in m481.iter().enumerate() {
            self.df_spec_buf[DF_ORDER - 1][k] = self.mask_spec_buf[0][k] * gain;
        }

        self.df_coefs_buf.rotate_left(1);
        let coefs_new = &mut self.df_coefs_buf[2];
        for f in 0..NB_DF {
            for o in 0..DF_ORDER {
                let idx = f * 10 + o * 2;
                let re = df_out[idx].tanh() + self.cp[idx];
                let im = df_out[idx + 1].tanh() + self.cp[idx + 1];
                coefs_new[o * NB_DF + f] = Complex32::new(re, im);
            }
        }

        // Apply 5-tap complex FIR filter on low 96 bins; copy delayed masked spectrum for 96..481.
        self.spec_out.copy_from_slice(&self.df_spec_buf[2]);
        let coefs_use = &self.df_coefs_buf[0];
        for f in 0..NB_DF {
            let mut acc = Complex32::ZERO;
            for o in 0..DF_ORDER {
                acc += self.df_spec_buf[o][f] * coefs_use[o * NB_DF + f];
            }
            self.spec_out[f] = acc;
        }
        // realfft requires DC and Nyquist imaginary parts to be zero.
        self.spec_out[0].im = 0.0;
        self.spec_out[BINS - 1].im = 0.0;

        // 9. ISTFT synthesis (`realfft` inverse is unscaled, cancelling `inv_wnorm = 960`)
        self.fft_inv
            .process_with_scratch(&mut self.spec_out, &mut self.fft_time, &mut self.fft_scratch_inv)
            .map_err(|e| format!("IFFT error: {e}"))?;
        for (i, dst) in clean.iter_mut().enumerate() {
            *dst = self.synthesis_mem[i] + self.fft_time[i] * self.window[i];
            self.synthesis_mem[i] = self.fft_time[FRAME + i] * self.window[FRAME + i];
        }
        Ok(())
    }

    fn run_dprnn(
        &mut self,
        f_len: usize,
        is_erb: bool,
        f16_base: usize,
        f32_base: usize,
        bi: usize,
    ) {
        let w_intra = self.weights.w(f16_base, 2 * 3 * C * C);
        let r_intra = self.weights.w(f16_base + 24_576, 2 * 3 * C * C);
        let w_fc_intra = self.weights.w(f16_base + 49_152, C * 2 * C);
        let w_inter_ih = self.weights.w(f16_base + 57_344, 3 * C * C);
        let w_inter_hh = self.weights.w(f16_base + 69_632, 3 * C * C);
        let w_fc_inter = self.weights.w(f16_base + 81_920, C * C);

        let b_intra = self.weights.b(f32_base, 2 * 6 * C);
        let b_fc_intra = self.weights.b(f32_base + 768, C);
        let ln_intra_w = self.weights.b(f32_base + 832, C);
        let ln_intra_b = self.weights.b(f32_base + 896, C);
        let b_inter_ih = self.weights.b(f32_base + 960, 3 * C);
        let b_inter_hh = self.weights.b(f32_base + 1_152, 3 * C);
        let b_fc_inter = self.weights.b(f32_base + 1_344, C);
        let ln_inter_w = self.weights.b(f32_base + 1_408, C);
        let ln_inter_b = self.weights.b(f32_base + 1_472, C);

        let x = if is_erb { &mut self.e3_dp[..f_len * C] } else { &mut self.c1[..f_len * C] };
        let h_state = if is_erb {
            &mut self.h_dprnn_erb[bi][..f_len * C]
        } else {
            &mut self.h_dprnn_df[bi][..f_len * C]
        };

        // 1. Intra-frequency Bidirectional GRU (ONNX gate order: z, r, n with linear_before_reset=1)
        // Batch input projections W_fwd @ x and W_bwd @ x across all `f_len` bins first.
        (self.gemm)(
            &w_intra[..3 * C * C],
            x,
            &b_intra[..3 * C],
            &mut self.dp_wx_fwd[..f_len * 3 * C],
            f_len,
            3 * C,
            C,
            false,
        );
        (self.gemm)(
            &w_intra[3 * C * C..],
            x,
            &b_intra[6 * C..9 * C],
            &mut self.dp_wx_bwd[..f_len * 3 * C],
            f_len,
            3 * C,
            C,
            false,
        );

        let mut h_fwd = [0.0f32; C];
        let mut h_bwd = [0.0f32; C];
        let mut rh = [0.0f32; 3 * C];
        let r_fwd = &r_intra[..3 * C * C];
        let rb_fwd = &b_intra[3 * C..6 * C];
        for f in 0..f_len {
            let wx = &self.dp_wx_fwd[f * 3 * C..(f + 1) * 3 * C];
            (self.matvec)(r_fwd, &h_fwd, rb_fwd, &mut rh);
            for i in 0..C {
                let z = sigmoid(wx[i] + rh[i]);
                let rg = sigmoid(wx[C + i] + rh[C + i]);
                let n = (wx[2 * C + i] + rg * rh[2 * C + i]).tanh();
                h_fwd[i] = (1.0 - z) * n + z * h_fwd[i];
            }
            self.dp_intra[f * 2 * C..f * 2 * C + C].copy_from_slice(&h_fwd);
        }
        let r_bwd = &r_intra[3 * C * C..];
        let rb_bwd = &b_intra[9 * C..12 * C];
        for f in (0..f_len).rev() {
            let wx = &self.dp_wx_bwd[f * 3 * C..(f + 1) * 3 * C];
            (self.matvec)(r_bwd, &h_bwd, rb_bwd, &mut rh);
            for i in 0..C {
                let z = sigmoid(wx[i] + rh[i]);
                let rg = sigmoid(wx[C + i] + rh[C + i]);
                let n = (wx[2 * C + i] + rg * rh[2 * C + i]).tanh();
                h_bwd[i] = (1.0 - z) * n + z * h_bwd[i];
            }
            self.dp_intra[f * 2 * C + C..(f + 1) * 2 * C].copy_from_slice(&h_bwd);
        }

        // fc_intra + LayerNorm + residual
        (self.gemm)(
            w_fc_intra,
            &self.dp_intra[..f_len * 2 * C],
            b_fc_intra,
            &mut self.dp_proj[..f_len * C],
            f_len,
            C,
            2 * C,
            false,
        );
        for f in 0..f_len {
            let p = &mut self.dp_proj[f * C..(f + 1) * C];
            layernorm_inplace(p, ln_intra_w, ln_intra_b);
            let xf = &mut x[f * C..(f + 1) * C];
            for i in 0..C {
                xf[i] += p[i];
            }
        }

        // 2. Inter-frame GRU (PyTorch GRUCell gate order: r, z, n), batched across all `f_len` bins
        (self.gemm)(
            w_inter_ih,
            x,
            b_inter_ih,
            &mut self.dp_wx_fwd[..f_len * 3 * C],
            f_len,
            3 * C,
            C,
            false,
        );
        (self.gemm)(
            w_inter_hh,
            h_state,
            b_inter_hh,
            &mut self.dp_wx_bwd[..f_len * 3 * C],
            f_len,
            3 * C,
            C,
            false,
        );
        for f in 0..f_len {
            let gi = &self.dp_wx_fwd[f * 3 * C..(f + 1) * 3 * C];
            let gh = &self.dp_wx_bwd[f * 3 * C..(f + 1) * 3 * C];
            let hf = &mut h_state[f * C..(f + 1) * C];
            for i in 0..C {
                let r = sigmoid(gi[i] + gh[i]);
                let z = sigmoid(gi[C + i] + gh[C + i]);
                let n = (gi[2 * C + i] + r * gh[2 * C + i]).tanh();
                hf[i] = (1.0 - z) * n + z * hf[i];
            }
        }

        // fc_inter + LayerNorm + residual
        (self.gemm)(
            w_fc_inter,
            h_state,
            b_fc_inter,
            &mut self.dp_proj[..f_len * C],
            f_len,
            C,
            C,
            false,
        );
        for f in 0..f_len {
            let p = &mut self.dp_proj[f * C..(f + 1) * C];
            layernorm_inplace(p, ln_inter_w, ln_inter_b);
            let xf = &mut x[f * C..(f + 1) * C];
            for i in 0..C {
                xf[i] += p[i];
            }
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
fn layernorm_inplace(x: &mut [f32], w: &[f32], b: &[f32]) {
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + 1e-5).sqrt();
    for i in 0..x.len() {
        x[i] = (x[i] - mean) * inv * w[i] + b[i];
    }
}

/// PyTorch `GRUCell` gate order: `r, z, n`.
fn gru_cell_pt<const N: usize>(
    x: &[f32],
    h: &mut [f32; N],
    w_ih: &[u16],
    b_ih: &[f32],
    w_hh: &[u16],
    b_hh: &[f32],
    matvec: MatvecFn,
) {
    let mut gi = [0.0f32; 3 * H];
    let mut gh = [0.0f32; 3 * H];
    matvec(w_ih, x, b_ih, &mut gi[..3 * N]);
    matvec(w_hh, h, b_hh, &mut gh[..3 * N]);
    for i in 0..N {
        let r = sigmoid(gi[i] + gh[i]);
        let z = sigmoid(gi[N + i] + gh[N + i]);
        let n = (gi[2 * N + i] + r * gh[2 * N + i]).tanh();
        h[i] = (1.0 - z) * n + z * h[i];
    }
}

#[allow(clippy::too_many_arguments)]
fn grouped_linear_relu(
    x: &[f32],
    w: &[u16], // [groups, out_g, in_g]
    bias: &[f32],
    out: &mut [f32],
    groups: usize,
    in_g: usize,
    out_g: usize,
    relu: bool,
    matvec: MatvecFn,
) {
    for g in 0..groups {
        let wg = &w[g * out_g * in_g..(g + 1) * out_g * in_g];
        let xg = &x[g * in_g..(g + 1) * in_g];
        let bg = &bias[g * out_g..(g + 1) * out_g];
        let og = &mut out[g * out_g..(g + 1) * out_g];
        matvec(wg, xg, bg, og);
        if relu {
            for v in og.iter_mut() {
                *v = v.max(0.0);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn conv_dw_pw_relu(
    x: &[f32],
    f_in: usize,
    stride: usize,
    dw: &[u16], // [C, 3]
    pw: &[u16], // [C, C]
    b: &[f32],  // [C]
    tmp: &mut [f32],
    out: &mut [f32],
    gemm: GemmFn,
) {
    let f_out = (f_in + 2 - 3) / stride + 1;
    let mut dw0 = [0.0f32; C];
    let mut dw1 = [0.0f32; C];
    let mut dw2 = [0.0f32; C];
    for c in 0..C {
        dw0[c] = f16_to_f32(dw[c * 3]);
        dw1[c] = f16_to_f32(dw[c * 3 + 1]);
        dw2[c] = f16_to_f32(dw[c * 3 + 2]);
    }
    for fo in 0..f_out {
        let fi = fo * stride;
        let dst = &mut tmp[fo * C..(fo + 1) * C];
        let cur = &x[fi * C..(fi + 1) * C];
        for c in 0..C {
            dst[c] = cur[c] * dw1[c];
        }
        if fi > 0 {
            let prev = &x[(fi - 1) * C..fi * C];
            for c in 0..C {
                dst[c] += prev[c] * dw0[c];
            }
        }
        if fi + 1 < f_in {
            let next = &x[(fi + 1) * C..(fi + 2) * C];
            for c in 0..C {
                dst[c] += next[c] * dw2[c];
            }
        }
    }
    gemm(pw, &tmp[..f_out * C], b, &mut out[..f_out * C], f_out, C, C, true);
}

#[allow(clippy::too_many_arguments)]
fn subpixel_upsample(
    x: &[f32],
    f_in: usize,
    scale: usize,
    dw_all: &[u16], // [scale, C, 3]
    pw: &[u16],     // [C, C]
    b: &[f32],      // [C]
    tmp: &mut [f32],
    out: &mut [f32],
    gemm: GemmFn,
) {
    for s in 0..scale {
        let dw = &dw_all[s * C * 3..(s + 1) * C * 3];
        let mut dw0 = [0.0f32; C];
        let mut dw1 = [0.0f32; C];
        let mut dw2 = [0.0f32; C];
        for c in 0..C {
            dw0[c] = f16_to_f32(dw[c * 3]);
            dw1[c] = f16_to_f32(dw[c * 3 + 1]);
            dw2[c] = f16_to_f32(dw[c * 3 + 2]);
        }
        for fi in 0..f_in {
            let fo = fi * scale + s;
            let dst = &mut tmp[fo * C..(fo + 1) * C];
            let cur = &x[fi * C..(fi + 1) * C];
            for c in 0..C {
                dst[c] = cur[c] * dw1[c];
            }
            if fi > 0 {
                let prev = &x[(fi - 1) * C..fi * C];
                for c in 0..C {
                    dst[c] += prev[c] * dw0[c];
                }
            }
            if fi + 1 < f_in {
                let next = &x[(fi + 1) * C..(fi + 2) * C];
                for c in 0..C {
                    dst[c] += next[c] * dw2[c];
                }
            }
        }
    }
    let f_out = f_in * scale;
    gemm(pw, &tmp[..f_out * C], b, &mut out[..f_out * C], f_out, C, C, true);
}

fn add_skip_dw_relu(dst: &mut [f32], skip: &[f32], f_len: usize, w: &[u16], b: &[f32]) {
    let mut wf = [0.0f32; C];
    for c in 0..C {
        wf[c] = f16_to_f32(w[c]);
    }
    for f in 0..f_len {
        let d = &mut dst[f * C..(f + 1) * C];
        let s = &skip[f * C..(f + 1) * C];
        for c in 0..C {
            d[c] += (s[c] * wf[c] + b[c]).max(0.0);
        }
    }
}

/// IEEE 754 binary16 -> f32 conversion (scalar fallback).
#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let f = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let mut m = frac;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((m & 0x03ff) << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (frac << 13)
    };
    f32::from_bits(f)
}

fn dot_scalar(w: &[u16], x: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for (&wi, &xi) in w.iter().zip(x.iter()) {
        sum += f16_to_f32(wi) * xi;
    }
    sum
}

fn matvec_scalar(w: &[u16], x: &[f32], bias: &[f32], out: &mut [f32]) {
    let cols = x.len();
    for (row, (o, &b)) in out.iter_mut().zip(bias.iter()).enumerate() {
        *o = dot_scalar(&w[row * cols..(row + 1) * cols], x) + b;
    }
}

/// Batched matrix multiply: `out[n, m] = dot(w[m], x[n]) + bias[m]` with optional ReLU.
#[allow(clippy::too_many_arguments)]
fn gemm_scalar(
    w: &[u16],
    x: &[f32],
    bias: &[f32],
    out: &mut [f32],
    batch: usize,
    rows: usize,
    cols: usize,
    relu: bool,
) {
    for n in 0..batch {
        let xn = &x[n * cols..(n + 1) * cols];
        let on = &mut out[n * rows..(n + 1) * rows];
        matvec_scalar(w, xn, bias, on);
        if relu {
            for v in on.iter_mut() {
                *v = v.max(0.0);
            }
        }
    }
}

type DotFn = fn(&[u16], &[f32]) -> f32;
type MatvecFn = fn(&[u16], &[f32], &[f32], &mut [f32]);
type GemmFn = fn(&[u16], &[f32], &[f32], &mut [f32], usize, usize, usize, bool);

#[cfg(target_arch = "x86_64")]
fn select_kernels() -> (DotFn, MatvecFn, GemmFn) {
    if is_x86_feature_detected!("avx2")
        && is_x86_feature_detected!("fma")
        && is_x86_feature_detected!("f16c")
    {
        (dot_avx2_f16c_entry, matvec_avx2_f16c_entry, gemm_avx2_f16c_entry)
    } else {
        (dot_scalar, matvec_scalar, gemm_scalar)
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn select_kernels() -> (DotFn, MatvecFn, GemmFn) {
    (dot_scalar, matvec_scalar, gemm_scalar)
}

#[cfg(target_arch = "x86_64")]
fn dot_avx2_f16c_entry(w: &[u16], x: &[f32]) -> f32 {
    // SAFETY: `select_kernels` verified avx2 + fma + f16c before returning this fn pointer.
    unsafe { dot_avx2_f16c(w, x) }
}

#[cfg(target_arch = "x86_64")]
fn matvec_avx2_f16c_entry(w: &[u16], x: &[f32], bias: &[f32], out: &mut [f32]) {
    // SAFETY: `select_kernels` verified avx2 + fma + f16c before returning this fn pointer.
    unsafe { matvec_avx2_f16c(w, x, bias, out) }
}

#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
fn gemm_avx2_f16c_entry(
    w: &[u16],
    x: &[f32],
    bias: &[f32],
    out: &mut [f32],
    batch: usize,
    rows: usize,
    cols: usize,
    relu: bool,
) {
    // SAFETY: `select_kernels` verified avx2 + fma + f16c before returning this fn pointer.
    unsafe { gemm_avx2_f16c(w, x, bias, out, batch, rows, cols, relu) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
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

/// 6-batch × 2-row tiled F16 GEMM: loads each weight vector once for 6 input vectors,
/// issuing 12 FMAs per 2 F16C conversions in 15 YMM registers with zero spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_avx2_f16c(
    w: &[u16],
    x: &[f32],
    bias: &[f32],
    out: &mut [f32],
    batch: usize,
    rows: usize,
    cols: usize,
    relu: bool,
) {
    use std::arch::x86_64::*;
    let wp = w.as_ptr();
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
                    let wv0 = _mm256_cvtph_ps(_mm_loadu_si128(wr0.add(c).cast()));
                    let wv1 = _mm256_cvtph_ps(_mm_loadu_si128(wr1.add(c).cast()));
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
                let b0 = bias[r];
                let b1 = bias[r + 1];
                let mut s0 = [
                    hsum256(a00) + b0,
                    hsum256(a01) + b0,
                    hsum256(a02) + b0,
                    hsum256(a03) + b0,
                    hsum256(a04) + b0,
                    hsum256(a05) + b0,
                ];
                let mut s1 = [
                    hsum256(a10) + b1,
                    hsum256(a11) + b1,
                    hsum256(a12) + b1,
                    hsum256(a13) + b1,
                    hsum256(a14) + b1,
                    hsum256(a15) + b1,
                ];
                for j in c..cols {
                    let wf0 = f16_to_f32(*wr0.add(j));
                    let wf1 = f16_to_f32(*wr1.add(j));
                    for k in 0..6 {
                        let v = *xs[k].add(j);
                        s0[k] += wf0 * v;
                        s1[k] += wf1 * v;
                    }
                }
                if relu {
                    for k in 0..6 {
                        out[(n + k) * rows + r] = s0[k].max(0.0);
                        out[(n + k) * rows + r + 1] = s1[k].max(0.0);
                    }
                } else {
                    for k in 0..6 {
                        out[(n + k) * rows + r] = s0[k];
                        out[(n + k) * rows + r + 1] = s1[k];
                    }
                }
                r += 2;
            }
            while r < rows {
                let wr = &w[r * cols..(r + 1) * cols];
                let b = bias[r];
                for k in 0..6 {
                    let v = dot_avx2_f16c(wr, &x[(n + k) * cols..(n + k + 1) * cols]) + b;
                    out[(n + k) * rows + r] = if relu { v.max(0.0) } else { v };
                }
                r += 1;
            }
            n += 6;
        }
        while n < batch {
            let xn = &x[n * cols..(n + 1) * cols];
            let on = &mut out[n * rows..(n + 1) * rows];
            matvec_avx2_f16c(w, xn, bias, on);
            if relu {
                for v in on.iter_mut() {
                    *v = v.max(0.0);
                }
            }
            n += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn matvec_avx2_f16c(w: &[u16], x: &[f32], bias: &[f32], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let cols = x.len();
    let rows = out.len();
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut row = 0usize;
    unsafe {
        while row + 4 <= rows {
            let r0 = wp.add(row * cols);
            let r1 = wp.add((row + 1) * cols);
            let r2 = wp.add((row + 2) * cols);
            let r3 = wp.add((row + 3) * cols);
            let mut a0 = _mm256_setzero_ps();
            let mut a1 = _mm256_setzero_ps();
            let mut a2 = _mm256_setzero_ps();
            let mut a3 = _mm256_setzero_ps();
            let mut c = 0usize;
            while c + 8 <= cols {
                let xv = _mm256_loadu_ps(xp.add(c));
                a0 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r0.add(c).cast())), xv, a0);
                a1 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r1.add(c).cast())), xv, a1);
                a2 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r2.add(c).cast())), xv, a2);
                a3 = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128(r3.add(c).cast())), xv, a3);
                c += 8;
            }
            for (k, acc) in [a0, a1, a2, a3].into_iter().enumerate() {
                let mut sum = hsum256(acc) + bias[row + k];
                let rk = wp.add((row + k) * cols);
                for j in c..cols {
                    sum += f16_to_f32(*rk.add(j)) * *xp.add(j);
                }
                out[row + k] = sum;
            }
            row += 4;
        }
        while row < rows {
            out[row] = dot_avx2_f16c(&w[row * cols..(row + 1) * cols], x) + bias[row];
            row += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_avx2_f16c(w: &[u16], x: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n = w.len().min(x.len());
    let wp = w.as_ptr();
    let xp = x.as_ptr();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut i = 0usize;
    unsafe {
        while i + 32 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i).cast()));
            let w1 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 8).cast()));
            let w2 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 16).cast()));
            let w3 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i + 24).cast()));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xp.add(i + 8)), acc1);
            acc2 = _mm256_fmadd_ps(w2, _mm256_loadu_ps(xp.add(i + 16)), acc2);
            acc3 = _mm256_fmadd_ps(w3, _mm256_loadu_ps(xp.add(i + 24)), acc3);
            i += 32;
        }
        acc0 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        while i + 8 <= n {
            let w0 = _mm256_cvtph_ps(_mm_loadu_si128(wp.add(i).cast()));
            acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xp.add(i)), acc0);
            i += 8;
        }
        let mut total = hsum256(acc0);
        while i < n {
            total += f16_to_f32(*wp.add(i)) * *xp.add(i);
            i += 1;
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn removes_noise() {
        let mut denoiser = Denoiser::load().unwrap();
        let mut seed = 1u32;
        let (mut noisy, mut clean) = ([0.0; FRAME], [0.0; FRAME]);

        for _ in 0..200 {
            noisy.fill_with(|| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (seed as f32 / u32::MAX as f32 - 0.5) * 0.2
            });
            denoiser.run(&noisy, &mut clean).unwrap();
        }

        let energy = |frame: &[f32]| frame.iter().map(|s| s * s).sum::<f32>();
        assert!(energy(&clean) < energy(&noisy) / 100.0);
    }

    #[test]
    fn matches_onnx_golden() {
        let mut denoiser = Denoiser::load().unwrap();
        let mut seed = 12345u32;
        let mut outs = Vec::with_capacity(20 * FRAME);
        let mut clean = [0.0f32; FRAME];
        let mut frame = [0.0f32; FRAME];
        for fi in 0..20 {
            for (i, slot) in frame.iter_mut().enumerate() {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let noise = (seed as f64 / u32::MAX as f64 - 0.5) * 0.02;
                let t = (fi * FRAME + i) as f64 / SAMPLE_RATE as f64;
                let s =
                    0.15 * (2.0 * PI * 180.0 * t).sin() * (0.5 + 0.5 * (2.0 * PI * 5.0 * t).sin())
                        + noise;
                *slot = s as f32;
            }
            denoiser.run(&frame, &mut clean).unwrap();
            outs.extend_from_slice(&clean);
        }
        let l2 = outs.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!((l2 - 0.458_594).abs() < 1e-3, "golden L2 mismatch: got {l2}");
        let expected = [-4.2e-5, -5.3e-5, -5.5e-5, -4.7e-5, -4.5e-5, -3.7e-5, -4.9e-5, -5.2e-5];
        for (i, &e) in expected.iter().enumerate() {
            let got = outs[16 * FRAME + i];
            assert!((got - e).abs() < 2e-5, "sample {i}: got {got}, expected {e}");
        }
    }

    #[test]
    fn avx2_matches_scalar_and_benchmark() {
        let weights = Weights::get();
        let x: Vec<f32> = (0..5 * 64).map(|i| ((i as f32) * 0.13).sin()).collect();
        let w = weights.w(F16_ERB_CONV1_PW, 64 * 64);
        let b = weights.b(F32_ERB_CONV1_B, 64);
        let (dot, matvec, gemm) = select_kernels();
        let mut out_s = vec![0.0f32; 5 * 64];
        let mut out_k = vec![0.0f32; 5 * 64];
        gemm_scalar(w, &x, b, &mut out_s, 5, 64, 64, true);
        gemm(w, &x, b, &mut out_k, 5, 64, 64, true);
        for i in 0..out_s.len() {
            assert!((out_s[i] - out_k[i]).abs() < 1e-4, "mismatch at {i}");
        }
        assert!((dot_scalar(&w[..64], &x[..64]) - dot(&w[..64], &x[..64])).abs() < 1e-4);
        let mut mv_s = [0.0f32; 64];
        let mut mv_k = [0.0f32; 64];
        matvec_scalar(w, &x[..64], b, &mut mv_s);
        matvec(w, &x[..64], b, &mut mv_k);
        for i in 0..64 {
            assert!((mv_s[i] - mv_k[i]).abs() < 1e-4);
        }

        // Measure pure-Rust DPDFNet2 frame time (100 frames = 1.0s of audio)
        let mut denoiser = Denoiser::load().unwrap();
        let frame = [0.01f32; FRAME];
        let mut clean = [0.0f32; FRAME];
        for _ in 0..10 {
            denoiser.run(&frame, &mut clean).unwrap();
        }
        let t0 = Instant::now();
        for _ in 0..100 {
            denoiser.run(&frame, &mut clean).unwrap();
        }
        let ms_per_frame = t0.elapsed().as_secs_f64() * 1000.0 / 100.0;
        eprintln!(
            "DPDFNet2 pure-Rust: {ms_per_frame:.3} ms/10ms frame (RTF={:.4})",
            ms_per_frame / 10.0
        );
        assert!(ms_per_frame < 5.0, "too slow: {ms_per_frame:.3} ms/frame");
    }
}
