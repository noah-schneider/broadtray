//! Core pure-Rust DSP and neural inference engines for Broadtray.

pub mod denoiser;
pub mod voiceprint;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
