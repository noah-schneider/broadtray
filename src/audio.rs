//! The audio path: microphone → denoiser → optional voiceprint gate → virtual cable.
//!
//! One thread owns every audio object. Windows' callbacks only raise a flag and signal the wake
//! event, so devices can come and go at any moment without two threads ever touching the same one
//! and idle costs zero polling wakeups.

use std::{
    convert::Infallible,
    ffi::c_void,
    ptr, slice,
    sync::{
        Mutex,
        atomic::{AtomicBool, AtomicUsize, Ordering::*},
    },
    thread,
    time::Duration,
};

use windows::{
    Win32::{
        Devices::FunctionDiscovery::{PKEY_Device_FriendlyName, PKEY_DeviceInterface_FriendlyName},
        Foundation::{HANDLE, PROPERTYKEY, WAIT_OBJECT_0},
        Media::Audio::*,
        System::{Com::*, Threading::*},
    },
    core::{BOOL, GUID, HSTRING, Owned, PCWSTR, Ref, implement, w},
};

use broadtray::{
    Result,
    denoiser::{Denoiser, FRAME, SAMPLE_RATE},
    voiceprint::{
        Campp, Decimator3x, ENROLL_VOICED_SAMPLES, ENROLL_VOICED_SECS, FRAME_16K, SR_16K,
        VoiceGate, VoiceProfile, is_voiced,
    },
};

use crate::Status;

/// The virtual cable we play into. Apps record from its other end.
const CABLE: &str = "VB-Audio Virtual Cable";

/// Room in each device's buffer, in samples (100 ms). A longer hiccup drops sound.
const BUFFER: usize = 10 * FRAME;

/// Sound to keep queued for the cable, in samples (20 ms).
const QUEUE: usize = 2 * FRAME;

/// The endpoint id of the chosen microphone, or `None` to follow the Windows default.
static CHOICE: Mutex<Option<String>> = Mutex::new(None);

/// Active enrolled voiceprint (if any).
static VOICE_PROFILE: Mutex<Option<VoiceProfile>> = Mutex::new(None);

/// Raised when the devices or the choice may have changed.
static CHANGED: AtomicBool = AtomicBool::new(false);

/// Raised when a session on the virtual cable is created, disconnected, or changes state.
static SESSIONS_CHANGED: AtomicBool = AtomicBool::new(false);

/// Raised when the voiceprint profile or enabled state changed.
static VOICE_CHANGED: AtomicBool = AtomicBool::new(false);

/// Raised while 20-second voiceprint enrollment is requested / active.
static ENROLLING: AtomicBool = AtomicBool::new(false);

/// Current enrollment progress in whole voiced seconds (`0..=ENROLL_VOICED_SECS`).
static ENROLL_SECS: AtomicUsize = AtomicUsize::new(0);

/// Auto-reset Win32 event that wakes the idle loop without polling.
static WAKE: AtomicUsize = AtomicUsize::new(0);

fn wake() {
    let raw = WAKE.load(Acquire);
    if raw != 0 {
        // SAFETY: `WAKE` holds an event created in `run` that lives for the entire process.
        let _ = unsafe { SetEvent(HANDLE(raw as *mut c_void)) };
    }
}

pub fn choice() -> Option<String> {
    CHOICE.lock().unwrap().clone()
}

pub fn choose(microphone: Option<String>) {
    *CHOICE.lock().unwrap() = microphone;
    CHANGED.store(true, Release);
    wake();
}

/// Loads any saved voiceprint from disk at startup.
pub fn init_voiceprint() {
    *VOICE_PROFILE.lock().unwrap() = VoiceProfile::load();
}

/// `(has_profile, is_enabled, enrolling_secs)` snapshot for the tray menu.
pub fn voiceprint_state() -> (bool, bool, Option<usize>) {
    let enrolling = ENROLLING.load(Acquire).then(|| ENROLL_SECS.load(Acquire));
    let guard = VOICE_PROFILE.lock().unwrap();
    match &*guard {
        Some(p) => (true, p.enabled, enrolling),
        None => (false, false, enrolling),
    }
}

pub fn set_voiceprint_enabled(enabled: bool) {
    let mut guard = VOICE_PROFILE.lock().unwrap();
    if let Some(profile) = guard.as_mut() {
        profile.enabled = enabled;
        let _ = profile.save();
        VOICE_CHANGED.store(true, Release);
        wake();
    }
}

pub fn clear_voiceprint() {
    *VOICE_PROFILE.lock().unwrap() = None;
    let _ = VoiceProfile::delete();
    VOICE_CHANGED.store(true, Release);
    wake();
}

pub fn start_enrollment() {
    ENROLL_SECS.store(0, Release);
    ENROLLING.store(true, Release);
    wake();
}

pub fn cancel_enrollment() {
    ENROLLING.store(false, Release);
    wake();
}

fn active_profile() -> Option<VoiceProfile> {
    VOICE_PROFILE.lock().unwrap().clone().filter(|p| p.enabled)
}

/// The microphones to choose from.
pub fn microphones() -> Result<Vec<Endpoint>> {
    let mut microphones = Devices::new()?.list(eCapture)?;
    microphones.retain(|microphone| !microphone.is_cable());
    Ok(microphones)
}

/// Keeps the cable supplied forever, reporting the microphone in use or what is wrong.
pub fn run(report: impl Fn(Status), notify: impl Fn(&str, &str)) -> ! {
    // SAFETY: plain calls. The wake event lives as long as this never-returning thread.
    let wake_event = unsafe {
        let _ = AvSetMmThreadCharacteristicsW(w!("Pro Audio"), &mut 0);
        CreateEventW(None, false, false, None).expect("CreateEventW failed")
    };
    WAKE.store(wake_event.0 as usize, Release);

    loop {
        // Unplugged devices, sleep and driver restarts all end up here: start afresh.
        let Err(error) = serve(&report, &notify, wake_event);
        report(Err(error.to_string()));
        thread::sleep(Duration::from_secs(1));
    }
}

fn serve(
    report: &impl Fn(Status),
    notify: &impl Fn(&str, &str),
    wake_event: HANDLE,
) -> Result<Infallible> {
    let devices = Devices::new()?;
    loop {
        CHANGED.store(false, Release);
        let microphone = Endpoint::new(devices.microphone()?)?;
        if microphone.is_cable() {
            return Err("The default microphone is the virtual cable. Pick a real one".into());
        }
        let mut cable = Cable::find(&devices)?;
        let ready = || {
            let label = if active_profile().is_some() {
                format!("{} (voice filter)", microphone.name)
            } else {
                microphone.name.clone()
            };
            report(Ok(label));
        };

        while !CHANGED.load(Acquire) {
            if ENROLLING.load(Acquire) {
                enroll(&devices, &microphone, &mut cable, report, notify)?;
                break;
            }
            VOICE_CHANGED.store(false, Release);
            SESSIONS_CHANGED.store(false, Release);
            if cable.in_use()? {
                stream(&devices, &microphone, &mut cable, ready)?;
                break;
            }
            ready();
            if !CHANGED.load(Acquire)
                && !SESSIONS_CHANGED.load(Acquire)
                && !VOICE_CHANGED.load(Acquire)
                && !ENROLLING.load(Acquire)
            {
                // Event-driven sleep: zero wakeups and zero CPU while idle.
                // SAFETY: `wake_event` is valid for the lifetime of the thread.
                unsafe { WaitForSingleObject(wake_event, INFINITE) };
            }
        }
    }
}

/// Captures 20 seconds of active denoised speech to build and persist a speaker voiceprint.
fn enroll(
    devices: &Devices,
    microphone: &Endpoint,
    cable: &mut Cable,
    report: &impl Fn(Status),
    notify: &impl Fn(&str, &str),
) -> Result<()> {
    let mut denoiser = Denoiser::load()?;
    let mut decimator = Decimator3x::new();
    let mut noisy = Vec::with_capacity(BUFFER);
    let mut clean = [0.0f32; FRAME];
    let mut pcm16 = [0.0f32; FRAME_16K];
    let mut voiced = Vec::with_capacity(ENROLL_VOICED_SAMPLES + FRAME_16K);
    let mut hangover = 0usize;
    let mut reported_secs = usize::MAX;

    notify(
        "Voice filter enrollment",
        "Speak naturally for 20 seconds. Pauses are skipped automatically.",
    );

    // SAFETY: `ready` outlives the stream that signals it.
    unsafe {
        let ready = Owned::new(CreateEventW(None, false, false, None)?);
        let (input, source) = open_microphone(&microphone.device)?;
        let mut player = if cable.in_use()? { Some(Player::start(&cable.input)?) } else { None };
        input.SetEventHandle(*ready)?;
        input.Start()?;

        while ENROLLING.load(Acquire) && voiced.len() < ENROLL_VOICED_SAMPLES {
            let secs = voiced.len() / SR_16K;
            if secs != reported_secs {
                reported_secs = secs;
                ENROLL_SECS.store(secs, Release);
                report(Ok(format!(
                    "Enrolling voice ({secs}/{ENROLL_VOICED_SECS}s) — speak naturally"
                )));
            }
            if WaitForSingleObject(*ready, 1000) != WAIT_OBJECT_0 {
                ENROLLING.store(false, Release);
                return Err("The microphone stopped sending sound".into());
            }
            record(&source, &mut noisy)?;
            let (frames, _) = noisy.as_chunks();
            for frame in frames {
                denoiser.run(frame, &mut clean)?;
                if let Some(p) = player.as_mut() {
                    p.play(&clean)?;
                }
                decimator.process(&clean, &mut pcm16);
                if is_voiced(&pcm16) {
                    hangover = 15; // keep 150 ms tail so natural consonants aren't clipped
                }
                if hangover > 0 {
                    hangover -= 1;
                    voiced.extend_from_slice(&pcm16);
                }
            }
            noisy.drain(..noisy.len() / FRAME * FRAME);

            if CHANGED.swap(false, AcqRel) && devices.microphone_id()? != microphone.id {
                ENROLLING.store(false, Release);
                return Ok(());
            }
        }
    }

    if !ENROLLING.swap(false, AcqRel) || voiced.len() < ENROLL_VOICED_SAMPLES {
        return Ok(());
    }

    report(Ok("Building voiceprint...".into()));
    drop(denoiser);
    let mut campp = Campp::load();
    match VoiceProfile::from_enrolled_audio(&mut campp, &voiced) {
        Ok(profile) => {
            let _ = profile.save();
            *VOICE_PROFILE.lock().unwrap() = Some(profile);
            notify(
                "Voice filter ready",
                "Only your voice will pass through. Toggle it anytime from the tray menu.",
            );
        }
        Err(e) => {
            notify("Voice enrollment failed", &e.to_string());
        }
    }
    Ok(())
}

/// Carries sound until another microphone is wanted, enrollment starts, or no app is listening.
fn stream(
    devices: &Devices,
    microphone: &Endpoint,
    cable: &mut Cable,
    started: impl Fn(),
) -> Result<()> {
    let mut denoiser = Denoiser::load()?;
    let mut gate = active_profile().map(VoiceGate::start);
    let mut noisy = Vec::with_capacity(BUFFER);
    let mut clean = [0.0; FRAME];

    // SAFETY: `ready` outlives the stream that signals it.
    unsafe {
        let ready = Owned::new(CreateEventW(None, false, false, None)?);
        let (input, source) = open_microphone(&microphone.device)?;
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
                if let Some(g) = gate.as_mut() {
                    g.process_frame(&mut clean);
                }
                player.play(&clean)?;
            }
            noisy.drain(..noisy.len() / FRAME * FRAME);

            // Hot-toggle voice filter without interrupting WASAPI playback.
            if VOICE_CHANGED.swap(false, AcqRel) {
                gate = active_profile().map(VoiceGate::start);
                started();
            }

            // Most device changes, like a monitor waking up, have nothing to do with us.
            let moved = CHANGED.swap(false, AcqRel) && devices.microphone_id()? != microphone.id;
            let session_check = SESSIONS_CHANGED.swap(false, AcqRel) || tick.is_multiple_of(100);
            let unheard = session_check && !cable.in_use()?;
            if moved || unheard || ENROLLING.load(Acquire) {
                break;
            }
        }
    }
    Ok(())
}

/// The physical microphone remains shared. Windows converts it to 48 kHz mono floats.
fn open_microphone(device: &IMMDevice) -> Result<(IAudioClient, IAudioCaptureClient)> {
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
    let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
        | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
        | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
    // SAFETY: the format is valid through Initialize and the device is a capture endpoint.
    unsafe {
        let client: IAudioClient = device.Activate(CLSCTX_ALL, None)?;
        client.Initialize(AUDCLNT_SHAREMODE_SHARED, flags, BUFFER_DURATION, 0, &format, None)?;
        let service = client.GetService()?;
        Ok((client, service))
    }
}

/// Appends everything recorded so far to `samples`.
///
/// # Safety
/// `source` must come from [`open_microphone`].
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

const BUFFER_DURATION: i64 = BUFFER as i64 * 10_000_000 / SAMPLE_RATE as i64; // 100 ns units

// VB-CABLE accepts packed 24-bit PCM in exclusive mode. Supply identical left and right
// samples so that clients can take either channel or downmix without losing level.
type CableFrame = [[u8; 3]; 2];

fn cable_format() -> WAVEFORMATEXTENSIBLE {
    const ALIGN: u16 = size_of::<CableFrame>() as u16;
    WAVEFORMATEXTENSIBLE {
        Format: WAVEFORMATEX {
            wFormatTag: 0xfffe, // WAVE_FORMAT_EXTENSIBLE
            nChannels: 2,
            nSamplesPerSec: SAMPLE_RATE,
            nAvgBytesPerSec: SAMPLE_RATE * u32::from(ALIGN),
            nBlockAlign: ALIGN,
            wBitsPerSample: 24,
            cbSize: (size_of::<WAVEFORMATEXTENSIBLE>() - size_of::<WAVEFORMATEX>()) as u16,
        },
        Samples: WAVEFORMATEXTENSIBLE_0 { wValidBitsPerSample: 24 },
        dwChannelMask: 3, // front left and right
        SubFormat: GUID::from_u128(0x00000001_0000_0010_8000_00aa00389b71), // PCM
    }
}

/// Keep the filtered mic out of the Windows playback mix used by screen recorders.
/// Only the cable's playback end is exclusive. Its recording end stays shareable.
struct Player {
    client: IAudioClient,
    sink: IAudioRenderClient,
    pace: Pace,
    capacity: usize,
}

impl Player {
    fn start(device: &Endpoint) -> Result<Self> {
        // SAFETY: the complete extended format lives through Initialize. Without EVENTCALLBACK
        // we can keep pacing writes from the mic clock and use variable-sized buffers.
        unsafe {
            let client: IAudioClient = device.device.Activate(CLSCTX_ALL, None)?;
            let format = cable_format();
            // Never fall back to shared rendering on contention or a settings change.
            client
                .Initialize(AUDCLNT_SHAREMODE_EXCLUSIVE, 0, BUFFER_DURATION, 0, &format.Format, None)
                .map_err(|e| format!("Cannot open {} exclusively ({:?}). Check exclusive mode and other cable users.", device.name, e.code()))?;
            let capacity = client.GetBufferSize()? as usize;
            if capacity < 2 * QUEUE {
                return Err("VB-CABLE buffer is too small for continuous audio".into());
            }
            let sink: IAudioRenderClient = client.GetService()?;
            sink.GetBuffer(QUEUE as u32)?;
            sink.ReleaseBuffer(QUEUE as u32, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)?;
            client.Start()?;
            Ok(Self { client, sink, pace: Pace::new(QUEUE), capacity })
        }
    }

    fn play(&mut self, frame: &[f32]) -> Result<()> {
        // SAFETY: each buffer is as long as requested and released before the next.
        unsafe {
            let mut queued = self.client.GetCurrentPadding()? as usize;
            if queued == 0 {
                // Either we just started, or the system hiccuped: leave slightly more room.
                queued = (self.pace.target + FRAME).min(self.capacity.min(BUFFER) / 2);
                self.pace = Pace::new(queued);
                self.sink.GetBuffer(queued as u32)?;
                self.sink.ReleaseBuffer(queued as u32, AUDCLNT_BUFFERFLAGS_SILENT.0 as u32)?;
            }
            let count = self.pace.resize(queued);
            if queued + count <= self.capacity {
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
        self.average += (queued as f32 - self.average) / 64.0;
        let correction = (self.target as f32 - self.average) / (FRAME / 2) as f32;
        FRAME.strict_add_signed((correction as isize).clamp(-4, 4))
    }
}

/// Resample and pack directly into the driver's buffer in one pass.
fn stretch(from: &[f32], to: &mut [CableFrame]) {
    let step = from.len() as f32 / to.len() as f32;
    for (i, sample) in to.iter_mut().enumerate() {
        let position = i as f32 * step;
        let left = position as usize;
        let right = (left + 1).min(from.len() - 1);
        let value = from[left] + (from[right] - from[left]) * position.fract();
        let pcm = ((value * 8_388_608.0).round() as i32).clamp(-8_388_608, 8_388_607);
        let [lo, mid, hi, _] = pcm.to_le_bytes();
        *sample = [[lo, mid, hi]; 2];
    }
}

/// A virtual cable: what is played into `input` can be recorded by other apps.
struct Cable {
    input: Endpoint,
    listeners: IAudioSessionManager2,
    notifier: IAudioSessionNotification,
    events: IAudioSessionEvents,
    tracked: Vec<IAudioSessionControl>,
}

impl Cable {
    fn find(devices: &Devices) -> Result<Self> {
        let find = |direction| -> Result<Endpoint> {
            let found = devices.list(direction)?.into_iter().find(Endpoint::is_cable);
            Ok(found.ok_or("Install VB-CABLE to connect to other apps")?)
        };
        // SAFETY: plain COM calls; `Drop` unregisters both callbacks.
        unsafe {
            let listeners: IAudioSessionManager2 =
                find(eCapture)?.device.Activate(CLSCTX_ALL, None)?;
            let notifier: IAudioSessionNotification = SessionNotifier.into();
            listeners.RegisterSessionNotification(&notifier)?;
            let events: IAudioSessionEvents = SessionEvents.into();
            Ok(Self { input: find(eRender)?, listeners, notifier, events, tracked: Vec::new() })
        }
    }

    /// Refreshes tracked sessions (so Windows delivers state transitions) and reports whether
    /// any app is recording from the cable.
    fn in_use(&mut self) -> Result<bool> {
        // SAFETY: plain COM calls on the single audio thread.
        unsafe {
            for session in self.tracked.drain(..) {
                let _ = session.UnregisterAudioSessionNotification(&self.events);
            }
            let sessions = self.listeners.GetSessionEnumerator()?;
            let mut active = false;
            for i in 0..sessions.GetCount()? {
                let session = sessions.GetSession(i)?;
                let state = session.GetState()?;
                if state == AudioSessionStateActive {
                    active = true;
                }
                if state != AudioSessionStateExpired
                    && session.RegisterAudioSessionNotification(&self.events).is_ok()
                {
                    self.tracked.push(session);
                }
            }
            Ok(active)
        }
    }
}

impl Drop for Cable {
    fn drop(&mut self) {
        // SAFETY: registered in `find` and `in_use`.
        unsafe {
            for session in self.tracked.drain(..) {
                let _ = session.UnregisterAudioSessionNotification(&self.events);
            }
            let _ = self.listeners.UnregisterSessionNotification(&self.notifier);
        }
    }
}

#[implement(IAudioSessionNotification)]
struct SessionNotifier;

impl IAudioSessionNotification_Impl for SessionNotifier_Impl {
    fn OnSessionCreated(&self, _: Ref<IAudioSessionControl>) -> windows::core::Result<()> {
        SESSIONS_CHANGED.store(true, Release);
        wake();
        Ok(())
    }
}

#[implement(IAudioSessionEvents)]
struct SessionEvents;

impl IAudioSessionEvents_Impl for SessionEvents_Impl {
    fn OnDisplayNameChanged(&self, _: &PCWSTR, _: *const GUID) -> windows::core::Result<()> {
        Ok(())
    }
    fn OnIconPathChanged(&self, _: &PCWSTR, _: *const GUID) -> windows::core::Result<()> {
        Ok(())
    }
    fn OnSimpleVolumeChanged(&self, _: f32, _: BOOL, _: *const GUID) -> windows::core::Result<()> {
        Ok(())
    }
    fn OnChannelVolumeChanged(
        &self,
        _: u32,
        _: *const f32,
        _: u32,
        _: *const GUID,
    ) -> windows::core::Result<()> {
        Ok(())
    }
    fn OnGroupingParamChanged(&self, _: *const GUID, _: *const GUID) -> windows::core::Result<()> {
        Ok(())
    }
    fn OnStateChanged(&self, _: AudioSessionState) -> windows::core::Result<()> {
        SESSIONS_CHANGED.store(true, Release);
        wake();
        Ok(())
    }
    fn OnSessionDisconnected(&self, _: AudioSessionDisconnectReason) -> windows::core::Result<()> {
        SESSIONS_CHANGED.store(true, Release);
        wake();
        Ok(())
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
        CHANGED.store(true, Release);
        wake();
        Ok(())
    }

    fn OnDeviceStateChanged(&self, _: &PCWSTR, _: DEVICE_STATE) -> windows::core::Result<()> {
        CHANGED.store(true, Release);
        wake();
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

    /// Simulates clocks that disagree and a bursty producer.
    #[test]
    fn queue_survives_drift_and_bursts() {
        for drift in [-0.001, 0.0, 0.001] {
            let mut pace = Pace::new(QUEUE);
            let mut queued = QUEUE as f64;
            for frame in 0..100_000 {
                if frame % 2 == 0 {
                    queued -= 2.0 * FRAME as f64 * (1.0 + drift);
                }
                queued += pace.resize(queued.max(0.0) as usize) as f64;
                let full = queued + FRAME as f64 > BUFFER as f64;
                assert!(!full && (frame % 2 != 1 || queued > 0.0), "{queued} queued at {drift}");
            }
        }
    }

    #[test]
    fn stretching_keeps_the_waveform() {
        let ramp: Vec<f32> = (0..FRAME).map(|i| i as f32 / FRAME as f32).collect();
        for count in FRAME - 4..=FRAME + 4 {
            let mut stretched = vec![[[0; 3]; 2]; count];
            stretch(&ramp, &mut stretched);
            for (i, sample) in stretched.iter().enumerate() {
                assert_eq!(sample[0], sample[1]);
                let [lo, mid, hi] = sample[0];
                let value = i32::from_le_bytes([lo, mid, hi, 0]) as f32 / 8_388_608.0;
                let expected = (i as f32 / count as f32).min(ramp[FRAME - 1]);
                assert!((value - expected).abs() < 0.000_001);
            }
        }
    }

    #[test]
    fn cable_pcm_clips_without_wrapping_and_preserves_silence() {
        let mut frames = [[[0; 3]; 2]; 7];
        stretch(&[-1.2, -1.0, -0.5, 0.0, 0.5, 1.0, 1.2], &mut frames);
        let min = [0, 0, 0x80];
        let max = [255, 255, 0x7f];
        let expected = [min, min, [0, 0, 0xc0], [0; 3], [0, 0, 0x40], max, max];
        assert_eq!(frames, expected.map(|sample| [sample; 2]));
    }
}
