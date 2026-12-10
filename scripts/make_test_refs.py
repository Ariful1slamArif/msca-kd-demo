"""
Write Python reference outputs for checking the browser pipeline.

For every PNG/JPG in --images this saves, in <images>/refs.json:
  - the 288x288 uint8 image after grayscale + CLAHE + pad + INTER_AREA
  - the 256x256 uint8 image after v2.Resize(256, antialias=True)
  - the normalised 1x3x256x256 float32 network input
  - the PyTorch ensemble probabilities (5 folds x flip TTA)

local_test/harness.html then runs the site's JavaScript on the same files and compares.
Keep the images in local_test/ (gitignored): they may come from the private dataset.

Usage:
    python scripts/make_test_refs.py --images local_test/images
"""

import argparse
import base64
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.model import CLASSES  # noqa: E402
from src.preprocess import load_one, eval_tf, IMG_SIZE  # noqa: E402
from torchvision.transforms import v2  # noqa: E402
from export_onnx import build  # noqa: E402

EXTS = {".png", ".jpg", ".jpeg"}
b64 = lambda a: base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=Path, required=True)
    a = ap.parse_args()

    model = build("ensemble", None)
    resize = v2.Resize(IMG_SIZE, antialias=True)
    refs = []
    for p in sorted(q for q in a.images.iterdir() if q.suffix.lower() in EXTS):
        cache = load_one(p)
        x3 = torch.from_numpy(cache)[None].repeat(3, 1, 1)
        resized = resize(x3)
        assert resized.dtype == torch.uint8
        x = eval_tf(x3)[None]
        with torch.no_grad():
            probs = model(x).numpy()[0]
        refs.append(dict(file=p.name, cache=b64(cache), resized=b64(resized[0].numpy()),
                         input=b64(x.numpy().astype(np.float32)), probs=probs.tolist(),
                         label=CLASSES[int(probs.argmax())]))
        print(f"{p.name:<28} {CLASSES[int(probs.argmax())]:<11} {probs.max():.4f}")
    (a.images / "refs.json").write_text(json.dumps(refs))
    print(f"wrote {a.images / 'refs.json'} ({len(refs)} images)")


if __name__ == "__main__":
    main()
