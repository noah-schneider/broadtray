//! Real-time neural noise removal for your microphone, in a tray icon and nothing else.
#![windows_subsystem = "windows"]

mod audio;
mod denoiser;
mod voiceprint;

use std::{
    env, fs, io, mem,
    path::PathBuf,
    sync::{LazyLock, Mutex},
    thread,
};

use windows::{
    Win32::{
        Foundation::*,
        System::{
            Com::{COINIT_MULTITHREADED, CoInitializeEx},
            LibraryLoader::GetModuleHandleW,
            Threading::CreateMutexW,
        },
        UI::{HiDpi::*, Shell::*, WindowsAndMessaging::*},
    },
    core::{HSTRING, PCWSTR, w},
};

use crate::voiceprint::ENROLL_VOICED_SECS;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

/// The microphone in use, or what is wrong.
type Status = std::result::Result<String, String>;

/// Window messages of our own.
const TRAY_CLICKED: u32 = WM_APP;
const STATUS_CHANGED: u32 = WM_APP + 1;
const BALLOON_NOTIFY: u32 = WM_APP + 2;

/// Enter was pressed on our icon. Missing from the `windows` crate.
const NIN_KEYSELECT: u32 = NIN_SELECT | 1;

/// Menu entries. Ids from `FIRST_MICROPHONE` on are microphones, and 0 means nothing was picked.
const QUIT: usize = 1;
const SYSTEM_DEFAULT: usize = 2;
const VOICE_TOGGLE: usize = 3;
const VOICE_ENROLL: usize = 4;
const VOICE_CLEAR: usize = 5;
const VOICE_CANCEL: usize = 6;
const FIRST_MICROPHONE: usize = 10;

static STATUS: Mutex<Status> = Mutex::new(Ok(String::new()));
static BALLOON: Mutex<Option<(String, String)>> = Mutex::new(None);

/// Sent by Explorer when it has restarted and forgotten our icon.
static TASKBAR_CREATED: LazyLock<u32> =
    LazyLock::new(|| unsafe { RegisterWindowMessageW(w!("TaskbarCreated")) });

fn main() -> Result<()> {
    // SAFETY: plain calls. The handles live as long as the process.
    unsafe {
        let _running = CreateMutexW(None, false, w!("Broadtray"))?;
        if GetLastError() == ERROR_ALREADY_EXISTS {
            return Ok(());
        }
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)?;
        CoInitializeEx(None, COINIT_MULTITHREADED).ok()?;

        let class = WNDCLASSW {
            lpfnWndProc: Some(window_proc),
            hInstance: GetModuleHandleW(None)?.into(),
            lpszClassName: w!("Broadtray"),
            ..Default::default()
        };
        RegisterClassW(&class);
        // Never shown. A message-only window would not hear about Explorer restarting.
        let window = CreateWindowExW(
            WINDOW_EX_STYLE::default(),
            class.lpszClassName,
            class.lpszClassName,
            WINDOW_STYLE::default(),
            0,
            0,
            0,
            0,
            None,
            None,
            Some(class.hInstance),
            None,
        )?;

        audio::choose(settings().and_then(fs::read_to_string).ok());
        audio::init_voiceprint();

        // Window handles are not `Send`, although any thread may post to them.
        let window_address = window.0 as usize;
        thread::spawn(move || {
            audio::run(
                |status| {
                    let window = HWND(window_address as _);
                    if mem::replace(&mut *STATUS.lock().unwrap(), status.clone()) != status {
                        let _ = PostMessageW(Some(window), STATUS_CHANGED, WPARAM(0), LPARAM(0));
                    }
                },
                |title, body| {
                    let window = HWND(window_address as _);
                    *BALLOON.lock().unwrap() = Some((title.to_owned(), body.to_owned()));
                    let _ = PostMessageW(Some(window), BALLOON_NOTIFY, WPARAM(0), LPARAM(0));
                },
            )
        });

        let mut message = MSG::default();
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            DispatchMessageW(&message);
        }
        let _ = Shell_NotifyIconW(NIM_DELETE, &tray_icon(window));
    }
    Ok(())
}

extern "system" fn window_proc(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT {
    match message {
        TRAY_CLICKED => {
            let event = l.0 as u32 & 0xffff;
            if matches!(event, WM_CONTEXTMENU | NIN_SELECT | NIN_KEYSELECT) {
                let (x, y) = (w.0 as i16, (w.0 >> 16) as i16);
                let _ = show_menu(window, x.into(), y.into());
            }
        }
        STATUS_CHANGED => show_status(window),
        BALLOON_NOTIFY => show_balloon(window),
        _ if message == *TASKBAR_CREATED => show_status(window),
        // SAFETY: passes the message on unchanged.
        _ => return unsafe { DefWindowProcW(window, message, w, l) },
    }
    LRESULT(0)
}

fn tray_icon(window: HWND) -> NOTIFYICONDATAW {
    NOTIFYICONDATAW {
        cbSize: size_of::<NOTIFYICONDATAW>() as u32,
        hWnd: window,
        Anonymous: NOTIFYICONDATAW_0 { uVersion: NOTIFYICON_VERSION_4 },
        ..Default::default()
    }
}

fn copy_utf16(dst: &mut [u16], text: &str) {
    let limit = dst.len().saturating_sub(1);
    for (to, from) in dst.iter_mut().take(limit).zip(text.encode_utf16()) {
        *to = from;
    }
}

/// Shows our icon and the microphone in use, or a warning sign and what is wrong.
fn show_status(window: HWND) {
    let mut icon = tray_icon(window);
    icon.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP;
    icon.uCallbackMessage = TRAY_CLICKED;

    // SAFETY: plain calls. Both images are shared and must not be freed.
    unsafe {
        let status = STATUS.lock().unwrap();
        let (Ok(text) | Err(text)) = &*status;
        icon.hIcon = match &*status {
            Ok(_) => {
                let program = GetModuleHandleW(None).unwrap_or_default().into();
                LoadIconW(Some(program), PCWSTR(1 as _))
            }
            Err(_) => LoadIconW(None, IDI_WARNING),
        }
        .unwrap_or_default();

        copy_utf16(&mut icon.szTip, &format!("Broadtray: {text}"));
        if !Shell_NotifyIconW(NIM_MODIFY, &icon).as_bool() {
            let _ = Shell_NotifyIconW(NIM_ADD, &icon);
            let _ = Shell_NotifyIconW(NIM_SETVERSION, &icon);
        }
    }
}

fn show_balloon(window: HWND) {
    let Some((title, body)) = BALLOON.lock().unwrap().take() else {
        return;
    };
    let mut icon = tray_icon(window);
    icon.uFlags = NIF_INFO;
    icon.dwInfoFlags = NIIF_INFO | NIIF_NOSOUND;
    copy_utf16(&mut icon.szInfoTitle, &title);
    copy_utf16(&mut icon.szInfo, &body);
    // SAFETY: plain call on the UI thread that owns the tray icon.
    unsafe {
        let _ = Shell_NotifyIconW(NIM_MODIFY, &icon);
    }
}

fn show_menu(window: HWND, x: i32, y: i32) -> Result<()> {
    let microphones = audio::microphones().unwrap_or_default();
    let choice = audio::choice();
    let (has_profile, enabled, enrolling) = audio::voiceprint_state();
    let check = |checked| if checked { MF_CHECKED } else { MF_UNCHECKED };

    // SAFETY: plain calls, and the menu is destroyed once.
    let picked = unsafe {
        let menu = CreatePopupMenu()?;
        AppendMenuW(menu, check(choice.is_none()), SYSTEM_DEFAULT, w!("System default"))?;
        AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
        for (i, microphone) in microphones.iter().enumerate() {
            let chosen = choice.as_ref() == Some(&microphone.id);
            let name = HSTRING::from(microphone.name.replace('&', "&&"));
            AppendMenuW(menu, check(chosen), FIRST_MICROPHONE + i, &name)?;
        }
        AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
        if let Some(secs) = enrolling {
            let label =
                HSTRING::from(format!("Cancel voice enrollment ({secs}/{ENROLL_VOICED_SECS}s)"));
            AppendMenuW(menu, MF_STRING, VOICE_CANCEL, &label)?;
        } else if has_profile {
            AppendMenuW(menu, check(enabled), VOICE_TOGGLE, w!("Voice filter (only my voice)"))?;
            let reenroll = HSTRING::from(format!("Re-enroll voice ({ENROLL_VOICED_SECS}s)"));
            AppendMenuW(menu, MF_STRING, VOICE_ENROLL, &reenroll)?;
            AppendMenuW(menu, MF_STRING, VOICE_CLEAR, w!("Clear voiceprint"))?;
        } else {
            let enroll = HSTRING::from(format!("Enroll voice filter ({ENROLL_VOICED_SECS}s)"));
            AppendMenuW(menu, MF_STRING, VOICE_ENROLL, &enroll)?;
        }
        AppendMenuW(menu, MF_SEPARATOR, 0, None)?;
        AppendMenuW(menu, MF_STRING, QUIT, w!("Quit"))?;

        // Without focus, the menu would not close when clicking elsewhere.
        let _ = SetForegroundWindow(window);
        let picked = TrackPopupMenu(menu, TPM_RETURNCMD | TPM_NONOTIFY, x, y, None, window, None);
        DestroyMenu(menu)?;
        picked.0 as usize
    };

    match picked {
        0 => {}
        // SAFETY: plain call.
        QUIT => unsafe { PostQuitMessage(0) },
        SYSTEM_DEFAULT => {
            audio::choose(None);
            let _ = fs::remove_file(settings()?);
        }
        VOICE_TOGGLE => audio::set_voiceprint_enabled(!enabled),
        VOICE_ENROLL => audio::start_enrollment(),
        VOICE_CLEAR => audio::clear_voiceprint(),
        VOICE_CANCEL => audio::cancel_enrollment(),
        _ if picked >= FIRST_MICROPHONE => {
            let id = &microphones[picked - FIRST_MICROPHONE].id;
            audio::choose(Some(id.clone()));
            fs::write(settings()?, id)?;
        }
        _ => {}
    }
    Ok(())
}

/// The file that remembers the chosen microphone. While following the default, there is none.
fn settings() -> io::Result<PathBuf> {
    let folder = env::var_os("APPDATA").ok_or(io::ErrorKind::NotFound)?;
    let folder = PathBuf::from(folder).join("Broadtray");
    fs::create_dir_all(&folder)?;
    Ok(folder.join("microphone.txt"))
}
