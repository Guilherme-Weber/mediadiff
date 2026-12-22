"""Runs local vision models one after another over a labeled pair file, each in a `llama-server`
started with the arguments the app uses (`ManagedLlamaServer::start` in `src/ai.rs`).

Usage: python scripts/vlm-run.py --server <llama-server.exe> --eval <pair_eval.exe>
           --pairs <pairs.jsonl> --out <dir> <model-dir> [<model-dir> ...]

A model directory holds one `*.gguf` and one `*mmproj*.gguf`. Writes `<out>/<dir name>.jsonl`
(existing files are kept) and prints the wall time and the peak GPU memory of the whole system.
"""

import argparse
import pathlib
import subprocess
import threading
import time
import urllib.request


def vram() -> int:
    o = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], capture_output=True, text=True)
    return int(o.stdout.split()[0])


def main() -> None:
    ap = argparse.ArgumentParser()
    for k in ("--server", "--eval", "--pairs", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--port", type=int, default=18099)
    ap.add_argument("models", nargs="+", type=pathlib.Path)
    a = ap.parse_args()
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for d in a.models:
        dst = out / f"{d.name}.jsonl"
        if dst.exists():
            continue
        g = sorted(d.glob("*.gguf"))
        proj = next(p for p in g if "mmproj" in p.name)
        model = next(p for p in g if "mmproj" not in p.name)
        idle, peak, stop = vram(), [0], threading.Event()

        def watch() -> None:
            while not stop.wait(0.5):
                peak[0] = max(peak[0], vram())

        with open(out / f"{d.name}.log", "w") as log:
            srv = subprocess.Popen([a.server, "-m", str(model), "--mmproj", str(proj), "--alias", model.stem, "-ngl", "99", "-c", "4096",
                                    "-fa", "on", "--reasoning", "off", "--reasoning-budget", "0", "--host", "127.0.0.1", "--port", str(a.port)],
                                   stdout=log, stderr=log)
        threading.Thread(target=watch, daemon=True).start()
        try:
            t = time.time()
            while True:
                if srv.poll() is not None:
                    raise RuntimeError(f"server exited with {srv.returncode}, see the log")
                try:
                    urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=2).close()
                    break
                except OSError:
                    if time.time() - t > 300:
                        raise RuntimeError("server not ready after 300 s") from None
                    time.sleep(0.5)
            load = time.time() - t
            t = time.time()
            tmp = dst.with_suffix(".part")
            with open(tmp, "w", encoding="utf-8") as o:
                subprocess.run([a.eval, "vlm", a.pairs, f"http://127.0.0.1:{a.port}"], stdout=o, check=True)
            tmp.rename(dst)
            print(f"{d.name}: load {load:.0f} s, run {time.time() - t:.0f} s, GPU memory {idle} -> {peak[0]} MiB", flush=True)
        except (RuntimeError, subprocess.CalledProcessError) as e:
            print(f"{d.name}: FAILED {e}", flush=True)
        finally:
            stop.set()
            srv.kill()
            srv.wait()


if __name__ == "__main__":
    main()
