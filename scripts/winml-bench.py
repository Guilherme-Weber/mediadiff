"""Spike c leftover: Windows ML (Windows App SDK, vendor EPs on demand) vs plain DirectML.

Windows ML's ExecutionProviderCatalog downloads and registers the certified execution
providers for this machine (NVIDIA: TensorRT-RTX). This script lists them, makes them ready,
then measures SSCD and DINOv2 S/B on each EP against DirectML, with parity against the
PyTorch reference outputs written by `scripts/export-models.py`.

Usage (separate venv: onnxruntime-windowsml + wasdk packages):
  python scripts/winml-bench.py <onnx-dir> <out.md>
"""

from __future__ import annotations

import asyncio
import pathlib
import sys
import time

import numpy as np
import onnxruntime as ort
from winui3.microsoft.windows.ai.machinelearning import ExecutionProviderCatalog
from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import InitializeOptions, initialize

MODELS = {"sscd_disc_mixup": 288, "dinov2_vits14": 224, "dinov2_vitb14": 224}


async def prepare(log) -> list:
    catalog = ExecutionProviderCatalog.get_default()
    providers = list(catalog.find_all_providers())
    log(f"catalog providers: {[(p.name, str(p.ready_state)) for p in providers]}")
    ready = []
    for p in providers:
        t = time.perf_counter()
        res = await p.ensure_ready_async()
        log(f"- {p.name}: ensure_ready status={res.status} in {time.perf_counter() - t:.1f}s; library {p.library_path}")
        if p.library_path:
            try:
                ort.register_execution_provider_library(p.name, p.library_path)
                ready.append(p)
            except Exception as e:  # already registered, or the EP refuses this ORT
                log(f"  register failed: {e}")
    return ready


def refs(onnx_dir: pathlib.Path, name: str, size: int):
    out = []
    for i in range(1, 5):
        x = np.fromfile(onnx_dir / f"{name}.ref{i}.input.f32", dtype=np.float32).reshape(1, 3, size, size)
        y = np.fromfile(onnx_dir / f"{name}.ref{i}.output.f32", dtype=np.float32).reshape(1, -1)
        out.append((x, y))
    return out


def session(path: pathlib.Path, ep: str):
    so = ort.SessionOptions()
    if ep == "DML":
        return ort.InferenceSession(str(path), so, providers=["DmlExecutionProvider"])
    devices = [d for d in ort.get_ep_devices() if d.ep_name == ep]
    if not devices:
        raise RuntimeError(f"no device for {ep}")
    so.add_provider_for_devices(devices, {})
    return ort.InferenceSession(str(path), so)


def bench(sess, size: int, batch: int, seconds: float = 6.0) -> float:
    x = np.random.default_rng(0).standard_normal((batch, 3, size, size), dtype=np.float32)
    name = sess.get_inputs()[0].name
    for _ in range(3):
        sess.run(None, {name: x})
    n, t = 0, time.perf_counter()
    while time.perf_counter() - t < seconds:
        sess.run(None, {name: x})
        n += batch
    return n / (time.perf_counter() - t)


def main() -> None:
    onnx_dir, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    lines = []

    def log(s: str) -> None:
        print(s, flush=True)
        lines.append(s)

    with initialize(options=InitializeOptions.ON_NO_MATCH_SHOW_UI):
        log(f"onnxruntime {ort.__version__}")
        ready = asyncio.run(prepare(log))
        log(f"ep devices: {[(d.ep_name, d.device.type) for d in ort.get_ep_devices()]}")
        eps = ["DML"] + [p.name for p in ready]
        log("")
        log("| Model | EP | session s | parity cos min | max abs diff | batch 1 img/s | batch 16 | batch 64 |")
        log("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |")
        for name, size in MODELS.items():
            for ep in eps:
                try:
                    t = time.perf_counter()
                    s = session(onnx_dir / f"{name}.onnx", ep)
                    ts = time.perf_counter() - t
                    inp = s.get_inputs()[0].name
                    cos, diff = 1.0, 0.0
                    for x, y in refs(onnx_dir, name, size):
                        z = s.run(None, {inp: x})[0].reshape(1, -1)
                        cos = min(cos, (z @ y.T).item() / float(np.linalg.norm(z) * np.linalg.norm(y)))
                        diff = max(diff, float(np.abs(z - y).max()))
                    rates = [bench(s, size, b) for b in (1, 16, 64)]
                    log(f"| {name} | {ep} | {ts:.1f} | {cos:.6f} | {diff:.1e} | {rates[0]:.0f} | {rates[1]:.0f} | {rates[2]:.0f} |")
                except Exception as e:
                    log(f"| {name} | {ep} | failed: {str(e).splitlines()[0][:150]} | | | | | |")
    with out.open("x", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
