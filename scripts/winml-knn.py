"""Spike c follow-up: the exact top-k graphs of build-knn-graph.py on Windows ML EPs.

Times one chunk graph (250,000 base vectors, f16 MatMul + TopK) per EP with 8,192 random
queries and extrapolates the 1M x 1M self-join like examples/knn_gpu.rs (4 chunks).
Usage (Windows ML venv): python scripts/winml-knn.py <graph-dir>
"""

import asyncio
import pathlib
import sys
import time

import numpy as np
import onnxruntime as ort
from winui3.microsoft.windows.ai.machinelearning import ExecutionProviderCatalog
from winui3.microsoft.windows.applicationmodel.dynamicdependency.bootstrap import initialize


async def register() -> None:
    for p in ExecutionProviderCatalog.get_default().find_all_providers():
        await p.ensure_ready_async()
        if p.library_path:
            ort.register_execution_provider_library(p.name, p.library_path)


def main() -> None:
    graph = pathlib.Path(sys.argv[1]) / "knn_chunk_0.onnx"
    with initialize():
        asyncio.run(register())
        q = np.random.default_rng(0).standard_normal((8192, 512), dtype=np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)
        for ep in ("DML", "NvTensorRTRTXExecutionProvider"):
            so = ort.SessionOptions()
            try:
                t = time.perf_counter()
                if ep == "DML":
                    s = ort.InferenceSession(str(graph), so, providers=["DmlExecutionProvider"])
                else:
                    so.add_provider_for_devices([d for d in ort.get_ep_devices() if d.ep_name == ep], {})
                    s = ort.InferenceSession(str(graph), so)
                ts = time.perf_counter() - t
                for batch in (256, 512):
                    s.run(None, {"query": q[:batch]})
                    t = time.perf_counter()
                    for i in range(0, len(q), batch):
                        s.run(None, {"query": q[i : i + batch]})
                    dt = time.perf_counter() - t
                    rate = len(q) / dt
                    print(f"{ep} batch {batch}: session {ts:.1f} s, one chunk {rate:.0f} queries/s; 1M self-join over 4 chunks ~{4 * 1_000_000 / rate:.0f} s", flush=True)
            except Exception as e:
                print(f"{ep}: failed: {str(e).splitlines()[0][:200]}", flush=True)


if __name__ == "__main__":
    main()
