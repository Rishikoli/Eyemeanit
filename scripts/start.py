"""Start EyeMeanIt on this computer with one command: the model server (llama.cpp) and the app.

  python scripts/start.py              # then open http://127.0.0.1:8000
  python scripts/start.py --open       # ...and open it in the browser
  python scripts/start.py --threads 6 --priority normal

Polite by default, so it can run on someone else's computer:
  - low priority: other programs always come first; the model just takes a little longer when the PC is busy;
  - a capped number of threads (see auto_threads), leaving cores free for the eye tracker and other programs;
  - it checks there is enough free memory (the model keeps about 5 GB loaded) and says so if not.
Between messages the model server is idle (about 0% CPU); it works for a few seconds per message.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "weights/Qwen3.5-4B-Q4_K_M.gguf"
# Local build name first, then the name on Hugging Face (lordrishi/eyemeanit-v4); same file.
LORA = next((p for p in (ROOT / "weights/eyemeanit-main-v4-lora-f16.gguf", ROOT / "weights/eyemeanit-v4-lora-f16.gguf")
             if p.exists()), ROOT / "weights/eyemeanit-v4-lora-f16.gguf")
# The adapter stays separate and runs at full precision on the 4-bit base. Merging it and re-quantizing to 4-bit
# rounded most of it away (held-out context-flip top-3 35% -> 13%, Dec 2), so there is no merged model.
NEED_GB = 5.5


def find_llama_server(given: str | None) -> str:
    if given:
        return given
    local = sorted(glob.glob(str(ROOT / "tools/llama-*/llama-server*")))
    found = local[-1] if local else shutil.which("llama-server")
    if not found:
        sys.exit("llama-server not found: install llama.cpp, or pass --llama-server PATH")
    return found


def auto_threads() -> int:
    """Threads for the model: all logical CPUs but four, at most eight, at least two.

    Measured on a 12-thread i5-1235U (Dec 2, v4, 10 messages): 2 threads (llama.cpp's default there) 7.5 s per
    message, 4 -> 6.9 s, 6 -> 6.8 s, 8 -> 5.8 s, 10 -> 5.6 s, with identical answers. Eight gets nearly all the gain
    and leaves four logical CPUs for the eye tracker and other programs; past that, memory speed is the limit.
    """
    logical = os.cpu_count() or 4
    return max(2, min(logical - 4, 8))


def free_gb() -> float | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    return None


def lower_priority() -> None:  # runs in the child before it starts (POSIX)
    try:
        os.nice(10)
    except OSError:
        pass


def wait_for(url: str, proc: subprocess.Popen, what: str, timeout: float = 180) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            sys.exit(f"{what} stopped while starting (exit code {proc.returncode}); see the messages above")
        try:
            with urllib.request.urlopen(url, timeout=2):
                return
        except OSError:
            time.sleep(1)
    sys.exit(f"{what} did not start within {timeout:.0f} s")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--threads", type=int, default=0, help="model threads (default: auto, the fast cores)")
    ap.add_argument("--priority", choices=["low", "normal"], default="low")
    ap.add_argument("--port", type=int, default=8000, help="app port")
    ap.add_argument("--llm-port", type=int, default=8081, help="model server port")
    ap.add_argument("--llama-server", default=None, help="path to llama-server (default: tools/ or PATH)")
    ap.add_argument("--model", default=None, help="GGUF model instead of the 4-bit base + v4 adapter")
    ap.add_argument("--open", action="store_true", help="open the app in the browser")
    a = ap.parse_args()

    threads = a.threads or auto_threads()
    if a.model:
        model_args = ["-m", a.model]
    else:
        model_args = ["-m", str(BASE), "--lora", str(LORA)]
    for f in model_args[1::2]:
        if not Path(f).exists():
            sys.exit(f"model file missing: {f}")

    gb = free_gb()
    if gb is not None and gb < NEED_GB:
        print(f"Warning: only {gb:.1f} GB of memory free; the model needs about {NEED_GB} GB. "
              "Close other programs, or expect the computer to slow down.", file=sys.stderr)

    low = a.priority == "low"
    cmd = [find_llama_server(a.llama_server), *model_args, "--port", str(a.llm_port), "-c", "4096", "--no-webui",
           "-ctxcp", "16", "-cms", "1", "-t", str(threads), "-tb", str(threads)]
    kw: dict = {}
    if low and os.name == "nt":
        kw["creationflags"] = subprocess.BELOW_NORMAL_PRIORITY_CLASS
    elif low:
        kw["preexec_fn"] = lower_priority
    print(f"Model: {Path(model_args[1]).name}{' + adapter' if '--lora' in model_args else ''} · "
          f"{threads} threads · {a.priority} priority")
    llm = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    procs = [llm]

    def stop(*_):
        for p in procs:
            if p.poll() is None:
                p.terminate()
        for p in procs:
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    print("Loading the model…")
    wait_for(f"http://127.0.0.1:{a.llm_port}/health", llm, "The model server")
    app = subprocess.Popen([sys.executable, str(ROOT / "demo/server.py"), "--llm-url", f"http://127.0.0.1:{a.llm_port}",
                            "--port", str(a.port)])
    procs.append(app)
    url = f"http://127.0.0.1:{a.port}"
    wait_for(url, app, "The app")
    print(f"\nEyeMeanIt is running: {url}   (Ctrl+C to stop)")
    if a.open:
        webbrowser.open(url)
    while all(p.poll() is None for p in procs):
        time.sleep(1)
    stop()


if __name__ == "__main__":
    main()
