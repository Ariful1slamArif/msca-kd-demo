"""
Export the MSCA-MobileNetV4 student (S2_MSCA_KD) to ONNX.

The ONNX model takes a preprocessed image (1x3x256x256, float32, ImageNet-normalised)
and returns class probabilities (1x5) in the training class order:
    Extraction, Caries, Crowned, Normal, RootCanal

It reproduces the notebook's evaluation, `predict(..., tta=True)`:
    p = 0.5 * (softmax(model(x)) + softmax(model(flip_w(x))))
In ensemble mode it also averages p over the five fold models, which is how the
notebook's hold-out test results were computed.

Usage:
    python scripts/export_onnx.py --mode single --fold 3
    python scripts/export_onnx.py --mode ensemble
"""

import argparse
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.model import MSCAStudent, CFG, TEACHER_DIM  # noqa: E402

CKPT_DIR = ROOT / "_source" / "drive"


def load_student(fold):
    m = MSCAStudent(teacher_dim=TEACHER_DIM)
    sd = torch.load(CKPT_DIR / f"S2_MSCA_KD_f{fold}.pt", map_location="cpu", weights_only=True)
    m.load_state_dict(sd, strict=True)
    return m.eval()


class TTAEnsemble(nn.Module):
    """Mean of softmax(logits) over models and over {x, horizontally flipped x}."""
    def __init__(self, models):
        super().__init__()
        self.models = nn.ModuleList(models)

    def forward(self, x):
        xf = torch.flip(x, dims=[3])
        probs = []
        for m in self.models:
            p = F.softmax(m(x)["logits"].float(), 1)
            p = 0.5 * (p + F.softmax(m(xf)["logits"].float(), 1))
            probs.append(p)
        return torch.stack(probs, 0).mean(0)


def build(mode, fold):
    folds = [fold] if mode == "single" else [0, 1, 2, 3, 4]
    return TTAEnsemble([load_student(f) for f in folds]).eval()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["single", "ensemble"], required=True)
    ap.add_argument("--fold", type=int, default=3)
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "model" / "student.onnx")
    a = ap.parse_args()

    model = build(a.mode, a.fold)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    x = torch.randn(1, 3, CFG.IMG_SIZE, CFG.IMG_SIZE)
    with torch.no_grad():
        torch.onnx.export(model, (x,), str(a.out), opset_version=17, dynamo=False,
                          input_names=["input"], output_names=["probs"])

    import onnx
    m = onnx.load(str(a.out))
    onnx.checker.check_model(m)
    ext = list(a.out.parent.glob(a.out.name + ".data"))
    size = a.out.stat().st_size + sum(f.stat().st_size for f in ext)
    print(f"exported {a.mode} ({'fold ' + str(a.fold) if a.mode == 'single' else 'folds 0-4'}) "
          f"-> {a.out}  {size / 1e6:.2f} MB  ops: {sorted({n.op_type for n in m.graph.node})}")


if __name__ == "__main__":
    main()
