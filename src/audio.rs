//! The audio path: microphone → denoiser → virtual cable.
//!
//! One thread owns every audio object. Windows' callbacks only raise a flag, so devices can
//! come and go at any moment without two threads ever touching the same one.

use std::{
    convert::Infallible,
    ptr, slice,
    sync::{
        Mutex,
        atomic::{AtomicBool, Ordering::Relaxed},
    },
    thread,
    time::Duration,
};

use windows::{
    Wdk::Graphics::Direct3D::{
        D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME, D3DKMTSetProcessSchedulingPriorityClass,
    },
    Win32::{
        Devices::FunctionDiscovery::{PKEY_Device_FriendlyName, PKEY_DeviceInterface_FriendlyName},
        Foundation::{PROPERTYKEY, WAIT_OBJECT_0},
        Media::Audio::*,
        System::{Com::*, Threading::*},
    },
    core::{HSTRING, Interface, Owned, PCWSTR, implement, w},
};

use crate::{
    Result, Status,
    denoiser::{self, Denoiser, FRAME, SAMPLE_RATE},
};

/// The virtual cable we play into. Apps record from its other end.
const CABLE: &str = "VB-Audio Virtual Cable";

/// Room in each device's buffer, in samples (100 ms). A longer hiccup drops sound.
const BUFFER: usize = 10 * FRAME;

/// Sound to keep queued for the cable, in samples (30 ms). An idling GPU needs up to 20 ms.
const QUEUE: usize = 3 * FRAME;

/// The endpoint id of the chosen microphone, or `None` to follow the Windows default.
static CHOICE: Mutex<Option<String>> = Mutex::new(None);

/// Raised when the devices or the choice may have changed.
static CHANGED: AtomicBool = AtomicBool::new(false);

pub fn choice() -> Option<String> {
    CHOICE.lock().unwrap().clone()
}

pub fn choose(microphone: Option<String>) {
    *CHOICE.lock().unwrap() = microphone;
    CHANGED.store(true, Relaxed);
}

/// The microphones to choose from.
pub fn microphones() -> Result<Vec<Endpoint>> {
    let mut microphones = Devices::new()?.list(eCapture)?;
    microphones.retain(|microphone| !microphone.is_cable());
    Ok(microphones)
}

/// Keeps the cable supplied forever, reporting the microphone in use or what is wrong.
pub fn run(report: impl Fn(Status)) -> ! {
    // SAFETY: plain calls. Being first in line for the CPU and the GPU prevents gaps when other
    // programs are busy. It costs them next to nothing, and we get by if Windows says no.
    unsafe {
        let _ = AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut 0);
        let _ = D3DKMTSetProcessSchedulingPriorityClass(
            GetCurrentProcess(),
            D3DKMT_SCHEDULINGPRIORITYCLASS_REALTIME,
        );
    }
    loop {
        // Unplugged devices, sleep and driver restarts all end up here: start afresh.
        let Err(error) = serve(&report);
        report(Err(error.to_string()));
        thread::sleep(Duration::from_secs(1));
    }
}

fn serve(report: &impl Fn(Status)) -> Result<Infallible> {
    denoiser::sdk()?;
    let devices = Devices::new()?;
    loop {
        CHANGED.store(false, Relaxed);
        let microphone = Endpoint::new(devices.microphone()?)?;
        if microphone.is_cable() {
            return Err("The default microphone is the virtual cable. Pick a real one".into());
        }
        let cable = Cable::find(&devices)?;
        let ready = || report(Ok(microphone.name.clone()));

        while !CHANGED.load(Relaxed) {
            if cable.in_use()? {
                stream(&devices, &microphone, &cable, ready)?;
                break;
            }
            ready();
            // ponytail: polling costs ~0.2% of one core; use session events if that matters.
            thread::sleep(Duration::from_millis(250));
        }
    }
}

/// Carries sound until another microphone is wanted or no app is listening.
fn stream(
    devices: &Devices,
    microphone: &Endpoint,
    cable: &Cable,
    started: impl Fn(),
) -> Result<()> {
    let mut denoiser = Denoiser::load()?;
    let mut noisy = Vec::with_capacity(BUFFER);
    let mut clean = [0.0; FRAME];

    // SAFETY: `ready` outlives the stream that signals it.
    unsafe {
        let ready = Owned::new(CreateEventW(None, false, false, None)?);
        let (input, source) = open(&microphone.device, AUDCLNT_STREAMFLAGS_EVENTCALLBACK)?;
        let mut player = Player::start(&cable.input)?;
        input.SetEventHandle(*ready)?;
        input.Start()?;
        started();

        for tick in 1u32.. {
            if WaitForSingleObject(*ready, 1000) != WAIT_OBJECT_0 {
                return Err("The microphone stopped sending sound".into());
            }
            record(&source, &mut noisy)?;
            let (frames, _) = noisy.as_chunks();
            for frame in frames {
                denoiser.run(frame, &mut clean)?;
                player.play(&clean)?;
            }
            noisy.drain(..noisy.len() / FRAME * FRAME);

            // Most device changes, like a monitor waking up, have nothing to do with us.
            let moved = CHANGED.swap(false, Relaxed) && devices.microphone_id()? != microphone.id;
            let unheard = tick.is_multiple_of(100) && !cable.in_use()?;
            if moved || unheard {
                break;
            }
        }
    }
    Ok(())
}

/// Opens a shared stream of 48 kHz mono floats. Windows converts from the device's own format.
///
/// # Safety
/// `T` must be the capture or render client that fits the device.
unsafe fn open<T: Interface>(device: &IMMDevice, flags: u32) -> Result<(IAudioClient, T)> {
    const FLOAT: u16 = 3; // WAVE_FORMAT_IEEE_FLOAT
    const BYTES: u16 = size_of::<f32>() as u16;
    let format = WAVEFORMATEX {
        wFormatTag: FLOAT,
        nChannels: 1,
        nSamplesPerSec: SAMPLE_RATE,
        nAvgBytesPerSec: SAMPLE_RATE * BYTES as u32,
        nBlockAlign: BYTES,
        wBitsPerSample: BYTES * 8,
        cbSize: 0,
    };
    let flags =
        flags | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    let duration = BUFFER as i64 * 10_000_000 / SAMPLE_RATE as i64; // in units of 100 ns
    unsafe {
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, duration, 0, &format, None)?;
        let service = client.GetService()?;
        Ok((client, service))
    }
}

/// Appends everything recorded so far to `samples`.
///
/// # Safety
/// `source` must come from [`open`].
unsafe fn record(source: &IAudioCaptureClient, samples: &mut Vec<f32>) -> Result<()> {
    unsafe {
        while source.GetNextPacketSize()? > 0 {
            let (mut data, mut count, mut flags) = (ptr::null_mut(), 0, 0);
            source.GetBuffer(&mut data, &mut count, &mut flags, None, None)?;
            if flags & AUDCLNT_BUFFERFLAGS_SILENT.0 as u32 != 0 {
                samples.resize(samples.len() + count as usize, 0.0);
            } else {
                samples.extend_from_slice(slice::from_raw_parts(data.cast(), count as usize));
            }
            source.ReleaseBuffer(count)?;
        }
    }
    Ok(())
}

/// Plays into the cable without gaps.
struct Player {
    client: IAudioClient,
    sink: IAudioRenderClient,
    pace: Pace,
}

impl Player {
    fn start(device: &Endpoint) -> Result<Self> {
        // SAFETY: a render client fits a cable's input.
        unsafe {
            let (client, sink) = open(&device.device, 0)?;
            client.Start()?;
            Ok(Self { client, sink, pace: Pace::new(0) })
        }
    }

    fn play(&mut self, frame: &[f32]) -> Result<()> {
        // SAFETY: each buffer is as long as requested and released before the next.
        unsafe {
            let mut queued = self.client.GetCurrentPadding()? as usize;
            if queued == 0 {
                // Either we just started, or the GPU was too busy: then leave more room.
                queued = (self.pace.target + FRAME).clamp(QUEUE, BUFFER / 2);
                self.pace = Pace::new(queued);
                self.sink.GetBuffer(queued as u32)?;
                self.sink.ReleaseBuffer(queued as u32, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)?;
            }
            let count = self.pace.resize(queued);
            if queued + count <= BUFFER {
                let buffer = self.sink.GetBuffer(count as u32)?;
                stretch(frame, slice::from_raw_parts_mut(buffer.cast(), count));
                self.sink.ReleaseBuffer(count as u32, 0)?;
            }
        }
        Ok(())
    }
}

/// Keeps the queue at its target by resizing frames.
///
/// The microphone and the cable run on separate clocks, so the queue would slowly run dry or
/// overflow. Resizing by at most 4 samples (under 1%) holds it steady, inaudibly.
struct Pace {
    target: usize,
    average: f32,
}

impl Pace {
    fn new(target: usize) -> Self {
        Self { target, average: target as f32 }
    }

    /// The size for the next frame, given how many samples are queued.
    fn resize(&mut self, queued: usize) -> usize {
        // The GPU delivers in bursts. Following each one would make the pitch wobble.
        self.average += (queued as f32 - self.average) / 64.0;
        let correction = (self.target as f32 - self.average) / (FRAME / 2) as f32;
        FRAME.strict_add_signed((correction as isize).clamp(-4, 4))
    }
}

/// Resamples `from` to fill `to`, interpolating linearly.
fn stretch(from: &[f32], to: &mut [f32]) {
    let step = from.len() as f32 / to.len() as f32;
    for (i, sample) in to.iter_mut().enumerate() {
        let position = i as f32 * step;
        let left = position as usize;
        let right = (left + 1).min(from.len() - 1);
        *sample = from[left] + (from[right] - from[left]) * position.fract();
    }
}

/// A virtual cable: what is played into `input` can be recorded by other apps.
struct Cable {
    input: Endpoint,
    listeners: IAudioSessionManager2,
}

impl Cable {
    fn find(devices: &Devices) -> Result<Self> {
        let find = |direction| -> Result<Endpoint> {
            let found = devices.list(direction)?.into_iter().find(Endpoint::is_cable);
            Ok(found.ok_or("Install VB-CABLE to connect to other apps")?)
        };
        // SAFETY: plain COM call.
        let listeners = unsafe { find(eCapture)?.device.Activate(CLSCTX_ALL, None)? };
        Ok(Self { input: find(eRender)?, listeners })
    }

    /// Whether any app is recording from the cable.
    fn in_use(&self) -> Result<bool> {
        // SAFETY: plain COM calls.
        unsafe {
            let sessions = self.listeners.GetSessionEnumerator()?;
            for i in 0..sessions.GetCount()? {
                if sessions.GetSession(i)?.GetState()? == AudioSessionStateActive {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }
}

/// One end of an audio device, such as a microphone.
pub struct Endpoint {
    pub id: String,
    pub name: String,
    adapter: String,
    device: IMMDevice,
}

impl Endpoint {
    fn new(device: IMMDevice) -> Result<Self> {
        // SAFETY: plain COM calls.
        let properties = unsafe { device.OpenPropertyStore(STGM_READ)? };
        let text = |key: &PROPERTYKEY| -> Result<String> {
            Ok(unsafe { properties.GetValue(key)? }.to_string())
        };
        Ok(Self {
            id: id(&device)?,
            name: text(&PKEY_Device_FriendlyName)?,
            adapter: text(&PKEY_DeviceInterface_FriendlyName)?,
            device,
        })
    }

    fn is_cable(&self) -> bool {
        // Windows may number the adapter, as in "2- VB-Audio Virtual Cable".
        self.adapter.ends_with(CABLE)
    }
}

fn id(device: &IMMDevice) -> Result<String> {
    // SAFETY: Windows hands us the string, and we free it once.
    unsafe {
        let raw = device.GetId()?;
        let id = raw.to_string();
        CoTaskMemFree(Some(raw.0.cast()));
        Ok(id?)
    }
}

/// Access to the audio devices. Raises [`CHANGED`] when they change, for as long as it lives.
struct Devices {
    all: IMMDeviceEnumerator,
    watcher: IMMNotificationClient,
}

impl Devices {
    fn new() -> Result<Self> {
        // SAFETY: `drop` unregisters the watcher again.
        unsafe {
            let all: IMMDeviceEnumerator = CoCreateInstance(&MMDeviceEnumerator, None, CLSCTX_ALL)?;
            let watcher = Watcher.into();
            all.RegisterEndpointNotificationCallback(&watcher)?;
            Ok(Self { all, watcher })
        }
    }

    fn list(&self, direction: EDataFlow) -> Result<Vec<Endpoint>> {
        // SAFETY: plain COM calls.
        unsafe {
            let found = self.all.EnumAudioEndpoints(direction, DEVICE_STATE_ACTIVE)?;
            (0..found.GetCount()?).map(|i| Endpoint::new(found.Item(i)?)).collect()
        }
    }

    /// The microphone to use: the chosen one or the Windows default.
    fn microphone(&self) -> Result<IMMDevice> {
        // SAFETY: plain COM calls.
        unsafe {
            let device = match choice() {
                Some(id) => self.all.GetDevice(&HSTRING::from(id)),
                None => self.all.GetDefaultAudioEndpoint(eCapture, eConsole),
            };
            match device {
                Ok(device) if device.GetState()? == DEVICE_STATE_ACTIVE => Ok(device),
                _ => Err("The microphone is not connected".into()),
            }
        }
    }

    fn microphone_id(&self) -> Result<String> {
        id(&self.microphone()?)
    }
}

impl Drop for Devices {
    fn drop(&mut self) {
        // SAFETY: registered in `new`. A failure leaves only a harmless flag-raiser behind.
        let _ = unsafe { self.all.UnregisterEndpointNotificationCallback(&self.watcher) };
    }
}

#[implement(IMMNotificationClient)]
struct Watcher;

impl IMMNotificationClient_Impl for Watcher_Impl {
    fn OnDefaultDeviceChanged(
        &self,
        _: EDataFlow,
        _: ERole,
        _: &PCWSTR,
    ) -> windows::core::Result<()> {
        CHANGED.store(true, Relaxed);
        Ok(())
    }

    fn OnDeviceStateChanged(&self, _: &PCWSTR, _: DEVICE_STATE) -> windows::core::Result<()> {
        CHANGED.store(true, Relaxed);
        Ok(())
    }

    fn OnDeviceAdded(&self, _: &PCWSTR) -> windows::core::Result<()> {
        Ok(())
    }

    fn OnDeviceRemoved(&self, _: &PCWSTR) -> windows::core::Result<()> {
        Ok(())
    }

    fn OnPropertyValueChanged(&self, _: &PCWSTR, _: &PROPERTYKEY) -> windows::core::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simulates clocks that disagree and a GPU that delivers four frames every 40 ms, late.
    #[test]
    fn queue_survives_drift_and_bursts() {
        for drift in [-0.001, 0.0, 0.001] {
            let mut pace = Pace::new(QUEUE);
            let mut queued = QUEUE as f64;
            for frame in 0..100_000 {
                if frame % 4 == 0 {
                    queued -= 4.0 * FRAME as f64 * (1.0 + drift);
                }
                queued += pace.resize(queued.max(0.0) as usize) as f64;
                let full = queued + FRAME as f64 > BUFFER as f64;
                assert!(!full && (frame % 4 != 3 || queued > 0.0), "{queued} queued at {drift}");
            }
        }
    }

    #[test]
    fn stretching_keeps_the_waveform() {
        let ramp: Vec<f32> = (0..FRAME).map(|i| i as f32).collect();
        for count in FRAME - 4..=FRAME + 4 {
            let mut stretched = vec![0.0; count];
            stretch(&ramp, &mut stretched);
            for (i, sample) in stretched.iter().enumerate() {
                let expected = i as f32 * FRAME as f32 / count as f32;
                assert!((sample - expected).abs() < 1.0);
            }
        }
    }
}
