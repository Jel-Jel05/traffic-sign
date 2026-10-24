"""
Create Test_augmented/ from Test_filtered/ by re-creating the SYNTHETIC defects found in the
training set (and absent from the clean GTSRB test images).

Evidence summary (see analysis/output/compare/ and Phase 1 report):
  * NOT augmentation (also present in clean GTSRB test): darkness, over-exposure/clipping,
    colour (Bayer) noise, natural blur  -> we do NOT add these.
  * Augmentation (visible only in training images), manual count on 100 random training images:
      dark polygon occluders ~23 %, translucent glare discs ~19 %, white streaks ~14 %,
      pixelation ~6 %, small rotations with black corners (a few %), no overlay ~28-30 %.
    Within one track the defect changes frame to frame -> independent random choice per image,
    normally a single defect per image.

Determinism: the RNG seed of every image is derived from its file name, so re-running the script
produces byte-identical output.
Writes Test_augmented/*.png and Test_augmented.csv (file_name,class,augmentation,params).
"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "Test_filtered"
DST = ROOT / "Test_augmented"
LABELS = ROOT / "Test_filtered.csv"
OUT_CSV = ROOT / "Test_augmented.csv"

# Probabilities taken from the manual count (normalised to 1).
AUG_PROBS = {
    "none": 0.29,
    "occluder": 0.24,
    "glare": 0.19,
    "streaks": 0.15,
    "pixelate": 0.05,
    "rotate": 0.06,
}


# WHY seed each file separately? Changing the order should not change its defect.
def rng_for(name: str) -> np.random.Generator:
    return np.random.default_rng(int(hashlib.md5(name.encode()).hexdigest()[:8], 16))


# ----------------------------------------------------------------------------- augmentations
def occluder(img, rng):
    """Random (often self-intersecting) dark polygon, opaque or semi-transparent, no anti-aliasing."""
    h, w = img.shape[:2]
    n = int(rng.integers(4, 10))
    cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
    spread = rng.uniform(0.5, 0.9) * min(h, w)
    pts = np.stack([cx + rng.uniform(-1, 1, n) * spread, cy + rng.uniform(-1, 1, n) * spread], 1)
    pts = np.round(pts).astype(np.int32)  # unsorted vertices -> bow-tie / star shapes as in training
    color = int(rng.integers(0, 50))
    alpha = float(rng.uniform(0.7, 1.0))
    layer = img.copy()
    cv2.fillPoly(layer, [pts], (color, color, color), lineType=cv2.LINE_8)
    out = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
    return out, {"vertices": n, "color": color, "alpha": round(alpha, 2)}


def glare(img, rng):
    """1-3 translucent white discs built from concentric rings (stepped edges) + small '+' sparkles."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    k = int(rng.integers(1, 4))
    params = []
    for _ in range(k):
        cx, cy = int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)
        r = rng.uniform(0.3, 0.7) * min(h, w)
        rings = int(rng.integers(3, 6))
        a = float(rng.uniform(0.10, 0.18))
        for i in range(rings):  # each smaller ring adds more white -> brighter centre
            mask = np.zeros((h, w), np.uint8)
            cv2.circle(mask, (cx, cy), max(1, int(r * (1 - i / rings))), 1, -1, lineType=cv2.LINE_8)
            m = mask.astype(bool)
            out[m] = out[m] * (1 - a) + 255 * a
        for _ in range(int(rng.integers(0, 2))):  # occasional small sparkle
            sx, sy = int(np.clip(cx + rng.normal(0, r / 3), 0, w - 1)), int(np.clip(cy + rng.normal(0, r / 3), 0, h - 1))
            s = max(1, int(round(min(h, w) / 25)))
            cv2.line(out, (sx - s, sy), (sx + s, sy), (255, 255, 255), 1, cv2.LINE_8)
            cv2.line(out, (sx, sy - s), (sx, sy + s), (255, 255, 255), 1, cv2.LINE_8)
        params.append({"r": round(r, 1), "rings": rings, "alpha": round(a, 2)})
    return np.clip(out, 0, 255).astype(np.uint8), {"discs": params}


def streaks(img, rng):
    """Short parallel white dashes (rain/snow), same angle within an image, semi-transparent."""
    h, w = img.shape[:2]
    n = int(rng.integers(6, 16))
    ang = np.deg2rad(rng.uniform(30, 70) * rng.choice([-1, 1]))
    length = rng.uniform(0.10, 0.18) * min(h, w)
    thick = max(1, int(round(min(h, w) / 30)))
    val = int(rng.integers(190, 250))
    alpha = float(rng.uniform(0.6, 0.9))
    layer = img.copy()
    for _ in range(n):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
        cv2.line(layer, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), (val, val, val), thick, cv2.LINE_8)
    out = cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)
    return out, {"n": n, "angle_deg": round(float(np.rad2deg(ang)), 1), "alpha": round(alpha, 2)}


def pixelate(img, rng):
    h, w = img.shape[:2]
    f = float(rng.uniform(1.8, 3.0))
    small = cv2.resize(img, (max(2, int(w / f)), max(2, int(h / f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST), {"factor": round(f, 2)}


def rotate(img, rng):
    h, w = img.shape[:2]
    ang = float(rng.uniform(5, 15) * rng.choice([-1, 1]))
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    out = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    return out, {"angle_deg": round(ang, 1)}


AUGS = {"occluder": occluder, "glare": glare, "streaks": streaks, "pixelate": pixelate, "rotate": rotate}


def main():
    labels = pd.read_csv(LABELS)
    if DST.exists():
        shutil.rmtree(DST)
    DST.mkdir()
    names, probabilities = list(AUG_PROBS), np.array(list(AUG_PROBS.values()))
    probabilities = probabilities / probabilities.sum()
    rows = []
    for f, c in zip(labels.file_name, labels["class"]):
        img = cv2.imdecode(np.fromfile(str(SRC / f), np.uint8), cv2.IMREAD_COLOR)
        rng = rng_for(f)
        kind = names[int(rng.choice(len(names), p=probabilities))]
        out, params = (img, {}) if kind == "none" else AUGS[kind](img, rng)
        encoded_successfully, encoded_image = cv2.imencode(".png", out)
        encoded_image.tofile(str(DST / f))
        rows.append({"file_name": f, "class": int(c), "augmentation": kind, "params": json.dumps(params)})
    df = pd.DataFrame(rows)
    df.to_csv(OUT_CSV, index=False)
    print(f"wrote {len(df)} images to {DST}")
    print(pd.crosstab(df["class"], df.augmentation, margins=True))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kinds = [k for k in AUG_PROBS if k != "none"]
    fig, axes = plt.subplots(len(kinds), 8, figsize=(10, 1.4 * len(kinds)))
    for r, k in enumerate(kinds):
        for ax, f in zip(axes[r], df[df.augmentation == k].sample(8, random_state=0).file_name):
            im = cv2.imdecode(np.fromfile(str(DST / f), np.uint8), cv2.IMREAD_COLOR)
            ax.imshow(cv2.cvtColor(cv2.resize(im, (64, 64), interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB))
        for ax in axes[r]:
            ax.axis("off")
        axes[r, 0].set_title(k, fontsize=8, loc="left")
    fig.tight_layout()
    fig.savefig(ROOT / "analysis" / "output" / "test_augmented_preview.png", dpi=100)


if __name__ == "__main__":
    main()
