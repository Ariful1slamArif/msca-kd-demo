"""
Check that the ONNX export gives the same output as PyTorch.

Runs every image in --images through the notebook's preprocessing, then through the
PyTorch model and the ONNX model (onnxruntime, CPU), and compares the softmax outputs.
Passes if max |diff| < 1e-4 and all top-1 predictions match.

Usage:
    python scripts/verify_onnx.py --images docs/samples --mode single --fold 3
    python scripts/verify_onnx.py --images docs/samples --mode ensemble
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.model import CLASSES  # noqa: E402
from src.preprocess import preprocess  # noqa: E402
from export_onnx import build  # noqa: E402

TOL = 1e-4
EXTS = {".png", ".jpg", ".jpeg"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, default=ROOT / "docs" / "model" / "student.onnx")
    ap.add_argument("--mode", choices=["single", "ensemble"], required=True)
    ap.add_argument("--fold", type=int, default=3)
    a = ap.parse_args()

    paths = sorted(p for p in a.images.iterdir() if p.suffix.lower() in EXTS)
    if len(paths) < 5:
        sys.exit(f"need at least 5 images in {a.images}, found {len(paths)}")

    model = build(a.mode, a.fold)
    sess = ort.InferenceSession(str(a.onnx), providers=["CPUExecutionProvider"])

    worst, all_match = 0.0, True
    print(f"{'image':<36} {'pytorch':<11} {'onnx':<11} {'conf':>7} {'max|diff|':>10}")
    for p in paths:
        x = preprocess(p)
        with torch.no_grad():
            pt = model(x).numpy()[0]
        ox = sess.run(None, {"input": x.numpy()})[0][0]
        d = float(np.abs(pt - ox).max())
        match = pt.argmax() == ox.argmax()
        worst, all_match = max(worst, d), all_match and match
        print(f"{p.name[:36]:<36} {CLASSES[pt.argmax()]:<11} {CLASSES[ox.argmax()]:<11} "
              f"{pt.max():7.4f} {d:10.2e}{'' if match else '  MISMATCH'}")

    ok = worst < TOL and all_match
    print(f"\nimages: {len(paths)} | max |softmax diff|: {worst:.2e} (limit {TOL:g}) | "
          f"top-1 all match: {all_match} | {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
