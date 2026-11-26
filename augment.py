"""OWNER: Member A (Robustness).
Contract: augment(img_bgr, rng: np.random.Generator) -> img_bgr (same shape/dtype)
Simulates the dataset's defects so the classifier sees more variety at training time.
Used by train.py only (never at prediction time).

Preview: python augment.py data/0/00000_00000_00000.png   -> writes augment_preview.png
"""
import sys

import cv2
import numpy as np


def _geometry(img, rng):
    """Small rotation, zoom and shift in one warp. No flips: a mirrored '20' is not a sign."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    m[0, 2] += rng.uniform(-0.08, 0.08) * w
    m[1, 2] += rng.uniform(-0.08, 0.08) * h
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def _photometric(img, rng):
    """Contrast, brightness and gamma: the dataset has many dark and washed-out frames."""
    f = img.astype(np.float32) / 255.0
    f = f * rng.uniform(0.7, 1.3) + rng.uniform(-0.12, 0.12)
    f = np.clip(f, 0.0, 1.0) ** rng.uniform(0.7, 1.5)
    return (f * 255.0).round().astype(np.uint8)


def _blur(img, rng):
    k = int(rng.choice([3, 5]))
    return cv2.GaussianBlur(img, (k, k), 0)


def _lowres(img, rng):
    """Shrink and enlarge again, like the small, pixelated far-away frames."""
    h, w = img.shape[:2]
    f = rng.uniform(0.5, 0.8)
    small = cv2.resize(img, (max(12, int(w * f)), max(12, int(h * f))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _noise(img, rng):
    n = rng.normal(0.0, rng.uniform(3, 10), img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)


def augment(img_bgr, rng):
    """One random variant of a raw BGR image, same shape and dtype."""
    out = _photometric(_geometry(img_bgr, rng), rng)
    r = rng.random()
    if r < 0.3:
        out = _blur(out, rng)
    elif r < 0.5:
        out = _lowres(out, rng)
    if rng.random() < 0.3:
        out = _noise(out, rng)
    return out


if __name__ == "__main__":
    img = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {sys.argv[1]}")
    rng = np.random.default_rng(0)
    tiles = [img] + [augment(img, rng) for _ in range(11)]
    tiles = [cv2.resize(t, (128, 128), interpolation=cv2.INTER_NEAREST) for t in tiles]
    grid = np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(3)])
    cv2.imwrite("augment_preview.png", grid)
    print("wrote augment_preview.png (top-left is the original)")