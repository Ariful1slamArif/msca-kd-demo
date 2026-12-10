"""
Evaluation preprocessing, copied from the training notebook.

load_one(): section 3 (CFG.USE_CLAHE = True, CFG.CACHE_SIZE = 288)
eval_tf:    section 5 (CFG.IMG_SIZE = 256, ImageNet mean/std)
XrayDS:     the grayscale image is repeated to 3 channels before eval_tf.
"""

import cv2
import numpy as np
import torch
from torchvision.transforms import v2

CACHE_SIZE = 288
IMG_SIZE = 256
USE_CLAHE = True
MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def load_one(p):
    """grayscale -> CLAHE -> zero-pad to square -> resize. Returns uint8 HxW or None."""
    try:
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    except Exception:
        img = None
    if img is None:
        return None
    if USE_CLAHE:
        # a CLAHE object is not thread-safe, so each call makes its own
        img = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    h, w = img.shape
    s = max(h, w)
    canvas = np.zeros((s, s), np.uint8)
    y0, x0 = (s - h) // 2, (s - w) // 2
    canvas[y0:y0 + h, x0:x0 + w] = img
    return cv2.resize(canvas, (CACHE_SIZE, CACHE_SIZE), interpolation=cv2.INTER_AREA)


eval_tf = v2.Compose([
    v2.Resize(IMG_SIZE, antialias=True),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(MEAN, STD),
])


def preprocess(p):
    """Image path -> 1x3x256x256 float32 tensor, exactly as at evaluation time."""
    img = load_one(p)
    if img is None:
        raise ValueError(f"cannot read {p}")
    x = torch.from_numpy(img)[None].repeat(3, 1, 1)      # 3xHxW uint8
    return eval_tf(x)[None]
