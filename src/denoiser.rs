//! Safe wrapper around the denoiser in NVIDIA's Audio Effects SDK.
//!
//! The SDK is installed separately, so its DLL is loaded at run time.

use std::{
    env,
    ffi::{CString, c_char, c_void},
    mem, ptr,
};

use windows::{
    Win32::{Foundation::HMODULE, System::LibraryLoader::*},
    core::{Error, HSTRING, PCSTR, s, w},
};

use crate::Result;

pub const SAMPLE_RATE: u32 = 48_000;

/// Mono samples per [`Denoiser::run`]: 10 ms, fixed by NVIDIA's model.
pub const FRAME: usize = 480;

type Handle = *mut c_void;

/// The folder of the SDK, which its installer stores in this variable.
pub fn sdk() -> Result<String> {
    Ok(env::var("NVAFX_SDK_DIR")
        .map_err(|_| "Install NVIDIA's Audio Effects SDK, then restart Broadtray")?)
}

/// NVIDIA's denoiser on the GPU. Create it, use it and drop it on the same thread.
pub struct Denoiser {
    run: unsafe extern "C" fn(Handle, *const *const f32, *const *mut f32, u32, u32) -> i32,
    effect: Effect,
    // Dropped last, because the effect lives in it.
    _context: Context,
}

impl Denoiser {
    pub fn load() -> Result<Self> {
        let sdk = sdk()?;
        let model = CString::new(format!(r"{sdk}\models\denoiser_48k.trtpkg"))?;
        let dll = HSTRING::from(format!(r"{sdk}\NVAudioEffects.dll"));

        // SAFETY: every signature matches nvAudioEffects.h, and the DLL is never unloaded.
        unsafe {
            let flags = LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS;
            let dll = LoadLibraryExW(&dll, None, flags)?;
            let create: unsafe extern "C" fn(*const c_char, *mut Handle) -> i32 =
                symbol(dll, s!("NvAFX_CreateEffect"))?;
            let set_string: unsafe extern "C" fn(Handle, *const c_char, *const c_char) -> i32 =
                symbol(dll, s!("NvAFX_SetString"))?;
            let set_u32: unsafe extern "C" fn(Handle, *const c_char, u32) -> i32 =
                symbol(dll, s!("NvAFX_SetU32"))?;
            let devices: unsafe extern "C" fn(Handle, *mut i32, *mut i32) -> i32 =
                symbol(dll, s!("NvAFX_GetSupportedDevices"))?;
            let load: unsafe extern "C" fn(Handle) -> i32 = symbol(dll, s!("NvAFX_Load"))?;

            let mut effect = Effect {
                handle: ptr::null_mut(),
                destroy: symbol(dll, s!("NvAFX_DestroyEffect"))?,
            };
            check(create(c"denoiser".as_ptr(), &mut effect.handle))?;
            check(set_string(effect.handle, c"model_path".as_ptr(), model.as_ptr()))?;
            check(set_u32(effect.handle, c"input_sample_rate".as_ptr(), SAMPLE_RATE))?;

            // The best GPU comes first.
            let (mut count, mut gpus) = (8, [0; 8]);
            check(devices(effect.handle, &mut count, gpus.as_mut_ptr()))?;
            let context = Context::new(gpus[0])?;
            check(set_u32(effect.handle, c"user_cuda_context".as_ptr(), 1))?;
            check(load(effect.handle))?;
            Ok(Self { run: symbol(dll, s!("NvAFX_Run"))?, effect, _context: context })
        }
    }

    pub fn run(&mut self, noisy: &[f32; FRAME], clean: &mut [f32; FRAME]) -> Result<()> {
        // SAFETY: the effect is loaded, and both buffers hold one mono frame.
        check(unsafe {
            (self.run)(self.effect.handle, &noisy.as_ptr(), &clean.as_mut_ptr(), FRAME as u32, 1)
        })
    }
}

struct Effect {
    handle: Handle,
    destroy: unsafe extern "C" fn(Handle) -> i32,
}

impl Drop for Effect {
    fn drop(&mut self) {
        // SAFETY: the SDK rejects a null handle, and any other came from NvAFX_CreateEffect.
        unsafe { (self.destroy)(self.handle) };
    }
}

/// A CUDA context that sleeps while the GPU works. The SDK's own would spin, wasting a fifth of
/// a CPU core.
struct Context {
    handle: Handle,
    destroy: unsafe extern "C" fn(Handle) -> i32,
}

impl Context {
    fn new(gpu: i32) -> Result<Self> {
        const SCHED_BLOCKING_SYNC: u32 = 4;
        // SAFETY: every signature matches cuda.h, and the DLL is never unloaded.
        unsafe {
            let cuda = LoadLibraryExW(w!("nvcuda.dll"), None, LOAD_LIBRARY_SEARCH_SYSTEM32)?;
            let init: unsafe extern "C" fn(u32) -> i32 = symbol(cuda, s!("cuInit"))?;
            let create: unsafe extern "C" fn(*mut Handle, u32, i32) -> i32 =
                symbol(cuda, s!("cuCtxCreate_v2"))?;
            let destroy = symbol(cuda, s!("cuCtxDestroy_v2"))?;

            let mut handle = ptr::null_mut();
            match (init(0), create(&mut handle, SCHED_BLOCKING_SYNC, gpu)) {
                (0, 0) => Ok(Self { handle, destroy }),
                (init, create) => Err(format!("CUDA failed with status {init}/{create}").into()),
            }
        }
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the handle came from cuCtxCreate and is not used again.
        unsafe { (self.destroy)(self.handle) };
    }
}

/// # Safety
/// `T` must be the function pointer type of the export called `name`.
unsafe fn symbol<T>(dll: HMODULE, name: PCSTR) -> Result<T> {
    const { assert!(size_of::<T>() == size_of::<usize>()) };
    unsafe {
        let function = GetProcAddress(dll, name).ok_or_else(Error::from_thread)?;
        Ok(mem::transmute_copy(&function))
    }
}

/// Turns an `NvAFX_Status` into a `Result`.
fn check(status: i32) -> Result<()> {
    match status {
        0 => Ok(()),
        8 => Err("The installed Audio Effects SDK is for a different GPU".into()),
        11 => Err("Noise removal needs an NVIDIA RTX GPU".into()),
        _ => Err(format!("NVIDIA's denoiser failed with status {status}").into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs an RTX GPU and the Audio Effects SDK.
    #[test]
    fn removes_noise() {
        let mut denoiser = Denoiser::load().unwrap();
        let mut seed = 1u32;
        let (mut noisy, mut clean) = ([0.0; FRAME], [0.0; FRAME]);

        // Two seconds of white noise. The model needs a moment to settle, so only the end counts.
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
}
