"""Live 3-state Windows benchmark for Broadtray (cold idle, active streaming, post-stream idle).

Measures private RAM, working set, loaded DLLs (including any CUDA/TensorRT DLLs), thread and
handle counts, CPU utilization (% of one core), GPU engine %, dedicated/shared VRAM, and
listener start/stop mic release latency.

Requirements:
    - Windows 10/11 with VB-Audio Virtual Cable installed
    - ffmpeg on PATH
    - Python 3.10+ with psutil, pycaw, comtypes (e.g. `uv run --with psutil --with pycaw --with comtypes ...`)

Usage:
    python benchmarks/bench_live.py path/to/broadtray.exe [label] [out.json]
"""
import ctypes
import json
import os
import subprocess
import sys
import time

import comtypes
import psutil
from pycaw.constants import CLSID_MMDeviceEnumerator
from pycaw.pycaw import IAudioSessionControl2, IAudioSessionManager2, IMMDeviceEnumerator

if len(sys.argv) < 2:
    sys.exit("Usage: python benchmarks/bench_live.py <broadtray.exe> [label] [out.json]")

EXE = sys.argv[1]
LABEL = sys.argv[2] if len(sys.argv) > 2 else "broadtray"
OUT_JSON = sys.argv[3] if len(sys.argv) > 3 else None

enum = comtypes.CoCreateInstance(
    CLSID_MMDeviceEnumerator, IMMDeviceEnumerator, comtypes.CLSCTX_INPROC_SERVER
)
default_mic_id = enum.GetDefaultAudioEndpoint(1, 0).GetId()


def all_procs(root_pid):
    try:
        root = psutil.Process(root_pid)
        procs = [root] + root.children(recursive=True)
        return [p for p in procs if p.is_running()]
    except psutil.NoSuchProcess:
        return []


def records_from(mic_id, root_pid):
    pids = {p.pid for p in all_procs(root_pid)}
    manager = (
        enum.GetDevice(mic_id)
        .Activate(IAudioSessionManager2._iid_, 23, None)
        .QueryInterface(IAudioSessionManager2)
    )
    sessions = manager.GetSessionEnumerator()
    for i in range(sessions.GetCount()):
        control = sessions.GetSession(i).QueryInterface(IAudioSessionControl2)
        if control.GetProcessId() in pids and control.GetState() == 1:
            return True
    return False


def wait(what, check, limit=10.0):
    start = time.perf_counter()
    while not check():
        if time.perf_counter() - start > limit:
            raise RuntimeError(f"Timed out waiting for: {what}")
        time.sleep(0.01)
    ms = (time.perf_counter() - start) * 1000.0
    print(f"  {what}: {ms:.0f} ms")
    return ms


def gpu_metrics(pids):
    if not pids:
        return {"dedicated_vram_mb": 0.0, "shared_vram_mb": 0.0, "gpu_util_pct": 0.0}
    pid_filter = "|".join(f"pid_{pid}_" for pid in pids)
    ps_cmd = f"""
$ded = 0.0; $shr = 0.0; $eng = 0.0
$m1 = Get-Counter '\\GPU Process Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue
if ($m1) {{ $ded = ($m1.CounterSamples | Where-Object {{ $_.InstanceName -match '{pid_filter}' }} | Measure-Object CookedValue -Sum).Sum / 1MB }}
$m2 = Get-Counter '\\GPU Process Memory(*)\\Shared Usage' -ErrorAction SilentlyContinue
if ($m2) {{ $shr = ($m2.CounterSamples | Where-Object {{ $_.InstanceName -match '{pid_filter}' }} | Measure-Object CookedValue -Sum).Sum / 1MB }}
$m3 = Get-Counter '\\GPU Engine(*)\\Utilization Percentage' -ErrorAction SilentlyContinue
if ($m3) {{ $eng = ($m3.CounterSamples | Where-Object {{ $_.InstanceName -match '{pid_filter}' }} | Measure-Object CookedValue -Sum).Sum }}
"$ded $shr $eng"
"""
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command", ps_cmd],
        capture_output=True,
        text=True,
    ).stdout.strip().split()
    if len(out) == 3:
        vals = [float(x.replace(",", ".")) for x in out]
        return {
            "dedicated_vram_mb": round(vals[0], 2),
            "shared_vram_mb": round(vals[1], 2),
            "gpu_util_pct": round(vals[2], 2),
        }
    return {"dedicated_vram_mb": 0.0, "shared_vram_mb": 0.0, "gpu_util_pct": 0.0}


def measure_state(root_pid, name, seconds=6.0):
    procs0 = all_procs(root_pid)
    t0 = time.perf_counter()
    cpu0 = {p.pid: sum(p.cpu_times()[:2]) for p in procs0}
    gpu_samples = []
    step = seconds / 3.0
    for _ in range(3):
        time.sleep(step)
        cur = all_procs(root_pid)
        gpu_samples.append(gpu_metrics([p.pid for p in cur]))

    dt = time.perf_counter() - t0
    procs1 = all_procs(root_pid)
    cpu_delta = sum(
        max(0.0, sum(p.cpu_times()[:2]) - cpu0.get(p.pid, 0.0)) for p in procs1
    )
    cpu_pct = (cpu_delta / dt) * 100.0

    priv_mb = sum(p.memory_info().private for p in procs1) / (1024 * 1024)
    ws_mb = sum(p.memory_info().rss for p in procs1) / (1024 * 1024)
    threads = sum(p.num_threads() for p in procs1)
    handles = sum(p.num_handles() for p in procs1)

    dlls = set()
    cuda_dlls = []
    for p in procs1:
        try:
            for m in p.memory_maps():
                base = os.path.basename(m.path).lower()
                if base.endswith(".dll"):
                    dlls.add(base)
                    if any(
                        k in base
                        for k in ("nvcuda", "nvinfer", "cublas", "cufft", "nvaudioeffects", "nvrtc")
                    ):
                        cuda_dlls.append(base)
        except Exception:
            pass

    ded_vram = max((g["dedicated_vram_mb"] for g in gpu_samples), default=0.0)
    shr_vram = max((g["shared_vram_mb"] for g in gpu_samples), default=0.0)
    gpu_util = sum(g["gpu_util_pct"] for g in gpu_samples) / max(1, len(gpu_samples))

    res = {
        "state": name,
        "process_count": len(procs1),
        "private_mb": round(priv_mb, 2),
        "working_set_mb": round(ws_mb, 2),
        "dll_count": len(dlls),
        "cuda_trt_dlls": sorted(set(cuda_dlls)),
        "threads": threads,
        "handles": handles,
        "cpu_core_pct": round(cpu_pct, 2),
        "dedicated_vram_mb": round(ded_vram, 2),
        "shared_vram_mb": round(shr_vram, 2),
        "gpu_engine_pct": round(gpu_util, 2),
    }
    print(
        f"[{LABEL} | {name}] priv={res['private_mb']:.2f}MB ws={res['working_set_mb']:.2f}MB "
        f"dlls={res['dll_count']} cuda_dlls={len(res['cuda_trt_dlls'])} thr={res['threads']} "
        f"hnd={res['handles']} cpu={res['cpu_core_pct']:.2f}% "
        f"vram={res['dedicated_vram_mb']:.1f}MB(sh:{res['shared_vram_mb']:.1f}MB) "
        f"gpu_eng={res['gpu_engine_pct']:.2f}%"
    )
    return res


def stop_existing():
    u = ctypes.WinDLL("user32")
    u.FindWindowW.restype = ctypes.c_void_p
    u.PostMessageW.argtypes = [ctypes.c_void_p, ctypes.c_uint, ctypes.c_size_t, ctypes.c_ssize_t]
    for p in psutil.process_iter(["name", "pid"]):
        if (p.info["name"] or "").lower() == "broadtray.exe":
            w = u.FindWindowW("Broadtray", None)
            if w:
                u.PostMessageW(w, 0x0012, 0, 0)
            try:
                p.wait(timeout=3)
            except psutil.TimeoutExpired:
                p.terminate()
                p.wait(timeout=3)


stop_existing()
time.sleep(0.5)
proc = subprocess.Popen([EXE])
root_pid = proc.pid
results = {"label": LABEL}

try:
    time.sleep(2.0)
    results["cold_idle"] = measure_state(root_pid, "cold_idle", 6.0)
    results["cold_idle_uses_mic"] = records_from(default_mic_id, root_pid)

    listener = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-f", "dshow",
            "-i", "audio=CABLE Output (VB-Audio Virtual Cable)",
            "-f", "null", "-",
        ],
        stdin=subprocess.PIPE,
    )
    try:
        results["start_ms"] = round(
            wait("listener -> streaming", lambda: records_from(default_mic_id, root_pid)), 1
        )
        time.sleep(2.5)
        results["streaming"] = measure_state(root_pid, "streaming", 8.0)
    finally:
        listener.communicate(b"q")

    results["stop_ms"] = round(
        wait("listener stopped -> mic released", lambda: not records_from(default_mic_id, root_pid)),
        1,
    )
    time.sleep(2.0)
    results["post_stream_idle"] = measure_state(root_pid, "post_stream_idle", 6.0)
finally:
    stop_existing()

if OUT_JSON:
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
print(json.dumps(results, indent=2))
