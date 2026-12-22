//! Micro- and macro-benchmarks for Broadtray's pure-Rust DPDFNet2 denoiser and CAM++
//! speaker verification engine.
//!
//! Run with: `cargo bench`

use std::{f64::consts::PI, hint::black_box, mem::size_of, time::Instant};

use broadtray::{
    denoiser::{Denoiser, FRAME, SAMPLE_RATE},
    voiceprint::{Campp, Decimator3x, FRAME_16K, SR_16K},
};

fn synth_speech_like(len: usize, sr: usize) -> Vec<f32> {
    let mut seed = 0x1234_5678u32;
    (0..len)
        .map(|i| {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = (seed as f64 / u32::MAX as f64 - 0.5) * 0.04;
            let t = i as f64 / sr as f64;
            let env = 0.5 + 0.5 * (2.0 * PI * 4.5 * t).sin();
            ((0.20 * (2.0 * PI * 165.0 * t).sin()
                + 0.12 * (2.0 * PI * 495.0 * t).sin()
                + 0.07 * (2.0 * PI * 1320.0 * t).cos())
                * env
                + noise) as f32
        })
        .collect()
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    let idx = ((sorted.len() - 1) as f64 * p).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn main() {
    println!("Broadtray Inference Benchmark");
    println!("=============================");
    println!("Denoiser heap struct size : {:.1} KB", size_of::<Denoiser>() as f64 / 1024.0);
    #[cfg(target_arch = "x86_64")]
    println!(
        "CPU SIMD backend          : {}",
        if is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
        {
            "AVX2 + FMA + F16C"
        } else {
            "Scalar fallback"
        }
    );
    println!();

    // 1. DPDFNet2-48kHz-HR (500 frames = 5.0 s of 48 kHz mono audio)
    let mut denoiser = Denoiser::load().expect("Denoiser::load failed");
    let signal_48k = synth_speech_like(550 * FRAME, SAMPLE_RATE as usize);
    let mut clean = [0.0f32; FRAME];

    // Warmup 50 frames (0.5 s)
    for chunk in signal_48k[..50 * FRAME].chunks_exact(FRAME) {
        denoiser.run(chunk.try_into().unwrap(), &mut clean).unwrap();
    }

    let mut frame_ms = Vec::with_capacity(500);
    let t_total = Instant::now();
    for chunk in signal_48k[50 * FRAME..550 * FRAME].chunks_exact(FRAME) {
        let t0 = Instant::now();
        denoiser.run(black_box(chunk.try_into().unwrap()), black_box(&mut clean)).unwrap();
        frame_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
    }
    let total_s = t_total.elapsed().as_secs_f64();
    frame_ms.sort_by(f64::total_cmp);
    let mean_ms = frame_ms.iter().sum::<f64>() / frame_ms.len() as f64;
    let rtf = total_s / 5.0;

    println!("1. DPDFNet2-48kHz-HR (500 x 10 ms frames @ 48 kHz):");
    println!(
        "   mean={mean_ms:.3} ms  p50={:.3} ms  p95={:.3} ms  p99={:.3} ms  max={:.3} ms",
        percentile(&frame_ms, 0.50),
        percentile(&frame_ms, 0.95),
        percentile(&frame_ms, 0.99),
        *frame_ms.last().unwrap(),
    );
    println!("   RTF={rtf:.4} ({:.1}% of 1 CPU core, budget=10.000 ms/frame)", rtf * 100.0);
    println!();

    // 2. 3x Anti-Aliased Decimator (48 kHz -> 16 kHz)
    let mut decimator = Decimator3x::new();
    let mut pcm16 = [0.0f32; FRAME_16K];
    let t_dec = Instant::now();
    for _ in 0..10 {
        for chunk in signal_48k[..500 * FRAME].chunks_exact(FRAME) {
            decimator.process(black_box(chunk.try_into().unwrap()), black_box(&mut pcm16));
        }
    }
    let dec_us = t_dec.elapsed().as_secs_f64() * 1e6 / 5_000.0;
    println!("2. Decimator3x (48 kHz -> 16 kHz, 15-tap FIR):");
    println!("   mean={dec_us:.2} us / 10 ms frame ({:.4}% of 1 core)", dec_us / 100.0);
    println!();

    // 3. CAM++ Speaker Verification (per-channel INT8)
    let mut campp = Campp::load();
    let signal_16k = synth_speech_like(2 * SR_16K, SR_16K);
    println!("3. CAM++ Speaker Embedding (per-channel INT8, 16 kHz Kaldi 80-mel FBank):");
    for &(label, samples, iters) in &[
        ("0.5 s utterance", SR_16K / 2, 20usize),
        ("0.9 s live gate", SR_16K * 9 / 10, 20usize),
        ("2.0 s enroll   ", 2 * SR_16K, 10usize),
    ] {
        let slice = &signal_16k[..samples];
        // Warmup
        black_box(campp.embed(slice));
        let mut times = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            black_box(campp.embed(black_box(slice)));
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        times.sort_by(f64::total_cmp);
        let mean = times.iter().sum::<f64>() / times.len() as f64;
        println!(
            "   {label}: mean={mean:.2} ms  p50={:.2} ms  p95={:.2} ms",
            percentile(&times, 0.50),
            percentile(&times, 0.95),
        );
    }
}
