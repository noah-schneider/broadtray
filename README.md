# Broadtray

NVIDIA noise removal for your microphone, in a tray icon and nothing else.

Broadtray does what NVIDIA Broadcast's noise removal does, with NVIDIA's own engine, but as one
small program without a window, an account, an updater or telemetry.

- **Follows your default microphone.** Switch it in Windows and Broadtray switches along. Or
  right-click the tray icon and pick one.
- **Idle until needed.** The microphone and the GPU are only used while an app is listening.
- **Survives your hardware.** When a device vanishes, Broadtray waits for it and carries on.

## Install

You need Windows 10 or 11 and an NVIDIA RTX graphics card.

1. Install the [Audio Effects redistributable][afx] for your graphics card. This is NVIDIA's
   engine.
2. Install [VB-CABLE][cable] and restart. This is the virtual microphone.
3. **Set your speakers and microphone as the Windows defaults again.** VB-CABLE's installer makes
   itself the default for both, and you will hear nothing until you change it back.
4. Start `broadtray.exe`. To start it with Windows, put a shortcut in the folder that
   <kbd>Win</kbd>+<kbd>R</kbd>, `shell:startup` opens.
5. In Discord, OBS or any other app, choose **CABLE Output** as the microphone.

A warning sign in the tray means that something is missing. Point at it to see what.

## Build

```
cargo build --release
```

`cargo test` needs an RTX card and the Audio Effects redistributable.

## How it works

```
microphone → denoiser on the GPU → VB-CABLE → your apps
```

- [`main.rs`](src/main.rs): the tray icon and its menu.
- [`audio.rs`](src/audio.rs): follows the devices and moves the sound.
- [`denoiser.rs`](src/denoiser.rs): the binding to NVIDIA's engine.

## Licence

[MIT](LICENSE). NVIDIA's engine and VB-CABLE are not included and have their own terms.
Broadtray is not affiliated with NVIDIA or VB-Audio.

[afx]: https://www.nvidia.com/en-us/geforce/broadcasting/broadcast-sdk/resources/
[cable]: https://vb-audio.com/Cable/
