"""Exports the embedding models to ONNX from the official weights, with a parity test.

Models (Stage 0, spike c):
- SSCD `sscd_disc_mixup` (ResNet-50, Meta, CVPR 2022): copy detection, 512-d descriptor.
  Official TorchScript from dl.fbaipublicfiles.com/sscd-copy-detection/.
- DINOv2 ViT-S/14 and ViT-B/14 (Meta): CLS embedding, 384-d / 768-d. Official weights from
  dl.fbaipublicfiles.com/dinov2/, architecture from the official repository (torch.hub).

Nothing from third-party ONNX conversions is used. Each export is checked against PyTorch on a
random tensor and on real images (cosine similarity and max abs difference), and the reference
outputs are written next to the models so the Rust spike can check its own execution providers.

Usage (in a Python venv with torch + onnx + onnxruntime):
    python scripts/export-models.py <weights-dir> <out-dir> <models> <image>...
    <models>: comma-separated subset of sscd_disc_mixup,dinov2_vits14,dinov2_vitb14
"""

import json
import pathlib
import sys

import numpy as np
import onnx
import onnxruntime as ort
import torch
from PIL import Image

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(path: pathlib.Path, size: int) -> np.ndarray:
    """Squash to size x size (bilinear), ImageNet normalization, NCHW float32."""
    img = Image.open(path).convert("RGB").resize((size, size), Image.BILINEAR)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None].copy()


class DinoCls(torch.nn.Module):
    """DINOv2 forward that returns the layer-normalized CLS token (the model's own `forward`)."""

    def __init__(self, model: torch.nn.Module):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def load_dino(weights: pathlib.Path, arch: str) -> torch.nn.Module:
    # Downloads and runs the official repository's hubconf (approved by the user on
    # 2026-12-14); the weights come from the local file, not from the hub.
    model = torch.hub.load("facebookresearch/dinov2", arch, pretrained=False, trust_repo=True)
    state = torch.load(weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    return DinoCls(model).eval()


def export(model: torch.nn.Module, size: int, out: pathlib.Path) -> None:
    dummy = torch.randn(1, 3, size, size)
    torch.onnx.export(
        model,
        (dummy,),
        str(out),
        input_names=["image"],
        output_names=["embedding"],
        dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(out)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main() -> None:
    weights = pathlib.Path(sys.argv[1])
    out_dir = pathlib.Path(sys.argv[2])
    wanted = sys.argv[3].split(",")
    images = [pathlib.Path(p) for p in sys.argv[4:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)

    models = {
        "sscd_disc_mixup": (
            lambda: torch.jit.load(str(weights / "sscd_disc_mixup.torchscript.pt")).eval(),
            288,
        ),
        "dinov2_vits14": (lambda: load_dino(weights / "dinov2_vits14_pretrain.pth", "dinov2_vits14"), 224),
        "dinov2_vitb14": (lambda: load_dino(weights / "dinov2_vitb14_pretrain.pth", "dinov2_vitb14"), 224),
    }
    report = {}
    for name, (load, size) in models.items():
        if name not in wanted:
            continue
        model = load()
        path = out_dir / f"{name}.onnx"
        export(model, size, path)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inputs = [np.random.default_rng(0).standard_normal((2, 3, size, size), dtype=np.float32)]
        inputs += [preprocess(p, size) for p in images]
        checks = []
        refs = []
        for i, x in enumerate(inputs):
            with torch.no_grad():
                want = model(torch.from_numpy(x)).numpy()
            got = sess.run(None, {"image": x})[0]
            checks.append(
                {
                    "input": "random batch of 2" if i == 0 else str(images[i - 1].name),
                    "cosine_min": min(cosine(w, g) for w, g in zip(want, got)),
                    "max_abs_diff": float(np.abs(want - got).max()),
                }
            )
            if i > 0:
                # Reference for the Rust spike: preprocessed input and PyTorch output.
                x.astype("<f4").tofile(out_dir / f"{name}.ref{i}.input.f32")
                want.astype("<f4").tofile(out_dir / f"{name}.ref{i}.output.f32")
                refs.append({"input": f"{name}.ref{i}.input.f32", "output": f"{name}.ref{i}.output.f32"})
        report[name] = {
            "input_size": size,
            "embedding_dim": int(got.shape[-1]),
            "onnx_bytes": path.stat().st_size,
            "parity": checks,
            "references": refs,
        }
        print(name, json.dumps(report[name]["parity"]))
    parity = out_dir / "parity.json"
    if parity.is_file():
        report = {**json.loads(parity.read_text(encoding="utf-8")), **report}
    parity.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"torch {torch.__version__}, onnx {onnx.__version__}, onnxruntime {ort.__version__}")


if __name__ == "__main__":
    main()
