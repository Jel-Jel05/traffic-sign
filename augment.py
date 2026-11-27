"""OWNER: Member A (Robustness).
Contract: augment(img_bgr, rng: np.random.Generator) -> img_bgr (same shape/dtype)
Simulates the dataset's defects so the classifier sees more variety at training time.
Used by train.py only (never at prediction time).

Preview: python augment.py data/0/00000_00000_00000.png   -> writes augment_preview.png
"""
import sys

import cv2
import numpy as np


DEFECT_PROBS = {"none": 0.10, "occluder": 0.30, "glare": 0.22, "streaks": 0.18, "pixelate": 0.10, "rotate": 0.10}
SECOND_DEFECT_PROB = 0.25 
BLUR_PROB = 0.20
NOISE_PROB = 0.30
SMALL = 40 
DARK = 70
MAX_DIGIT_COVER = 0.4 

def _geometry(img, rng):
    """Small rotation, zoom and shift in one warp. No flips: a mirrored '20' is not a sign."""
    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-10, 10), rng.uniform(0.9, 1.1))
    m[0, 2] += rng.uniform(-0.08, 0.08) * w
    m[1, 2] += rng.uniform(-0.08, 0.08) * h
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def _photometric(img, rng, dark):
    """Contrast, brightness and gamma. Dark images are only brightened (gamma <= 1)."""
    f = img.astype(np.float32) / 255.0
    f = f * rng.uniform(0.7, 1.3) + rng.uniform(-0.12, 0.12)
    gamma = rng.uniform(0.6, 1.0) if dark else rng.uniform(0.7, 1.4)
    f = np.clip(f, 0.0, 1.0) ** gamma
    return (f * 255.0).round().astype(np.uint8)


def _blur(img, rng):
    k = int(rng.choice([3, 5]))
    return cv2.GaussianBlur(img, (k, k), 0)


def _noise(img, rng):
    n = rng.normal(0.0, rng.uniform(3, 10), img.shape)
    return np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)

def _occluder(img, rng):
    """Dark polygon (often self-intersecting), opaque or semi-transparent.
    Redrawn until it hides at most MAX_DIGIT_COVER of the central disc, where the digit
    is; if no try fits, the image is returned without an occluder."""
    h, w = img.shape[:2]
    centre = np.zeros((h, w), np.uint8)
    cv2.circle(centre, (w // 2, h // 2), max(1, int(0.25 * min(h, w))), 1, -1)
    for _ in range(5):
        n = int(rng.integers(4, 10))
        cx, cy = rng.uniform(0.25, 0.75) * w, rng.uniform(0.25, 0.75) * h
        spread = rng.uniform(0.5, 0.9) * min(h, w)
        pts = np.stack([cx + rng.uniform(-1, 1, n) * spread,
                        cy + rng.uniform(-1, 1, n) * spread], 1)
        pts = np.round(pts).astype(np.int32)
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [pts], 1, lineType=cv2.LINE_8)
        if (mask & centre).sum() <= MAX_DIGIT_COVER * centre.sum():
            break
    else:
        return img
    color = int(rng.integers(0, 50))
    alpha = float(rng.uniform(0.7, 1.0))
    layer = img.copy()
    cv2.fillPoly(layer, [pts], (color, color, color), lineType=cv2.LINE_8)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def _glare(img, rng):
    """1-3 translucent white discs from concentric rings, with occasional '+' sparkles."""
    h, w = img.shape[:2]
    out = img.astype(np.float32)
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = int(rng.uniform(0.1, 0.9) * w), int(rng.uniform(0.1, 0.9) * h)
        r = rng.uniform(0.3, 0.7) * min(h, w)
        rings = int(rng.integers(3, 6))
        a = float(rng.uniform(0.10, 0.18))
        for i in range(rings):                  # smaller rings add more white
            mask = np.zeros((h, w), np.uint8)
            cv2.circle(mask, (cx, cy), max(1, int(r * (1 - i / rings))), 1, -1,
                       lineType=cv2.LINE_8)
            m = mask.astype(bool)
            out[m] = out[m] * (1 - a) + 255 * a
        for _ in range(int(rng.integers(0, 2))):
            sx = int(np.clip(cx + rng.normal(0, r / 3), 0, w - 1))
            sy = int(np.clip(cy + rng.normal(0, r / 3), 0, h - 1))
            s = max(1, int(round(min(h, w) / 25)))
            cv2.line(out, (sx - s, sy), (sx + s, sy), (255, 255, 255), 1, cv2.LINE_8)
            cv2.line(out, (sx, sy - s), (sx, sy + s), (255, 255, 255), 1, cv2.LINE_8)
    return np.clip(out, 0, 255).astype(np.uint8)


def _streaks(img, rng):
    """Short parallel white dashes (rain/snow), same angle within an image."""
    h, w = img.shape[:2]
    ang = np.deg2rad(rng.uniform(30, 70) * rng.choice([-1, 1]))
    length = rng.uniform(0.10, 0.18) * min(h, w)
    thick = max(1, int(round(min(h, w) / 30)))
    val = int(rng.integers(190, 250))
    alpha = float(rng.uniform(0.6, 0.9))
    layer = img.copy()
    for _ in range(int(rng.integers(6, 16))):
        x, y = rng.uniform(0, w), rng.uniform(0, h)
        dx, dy = np.cos(ang) * length / 2, np.sin(ang) * length / 2
        cv2.line(layer, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)),
                 (val, val, val), thick, cv2.LINE_8)
    return cv2.addWeighted(layer, alpha, img, 1 - alpha, 0)


def _pixelate(img, rng):
    h, w = img.shape[:2]
    f = float(rng.uniform(1.8, 3.0))
    small = cv2.resize(img, (max(2, int(w / f)), max(2, int(h / f))),
                       interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)


def _rotate(img, rng):
    """Rotation with black corners, as in the dataset."""
    h, w = img.shape[:2]
    ang = float(rng.uniform(5, 15) * rng.choice([-1, 1]))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


DEFECTS = {"occluder": _occluder, "glare": _glare, "streaks": _streaks,
           "pixelate": _pixelate, "rotate": _rotate}


def augment_with_info(img_bgr, rng):
    """Like augment(), but also returns the list of what was applied (for previews)."""
    small = min(img_bgr.shape[:2]) < SMALL
    out = _photometric(_geometry(img_bgr, rng), rng, dark=img_bgr.mean() < DARK)

    names = list(DEFECT_PROBS)
    probs = np.array([DEFECT_PROBS[n] for n in names], dtype=float)
    if small:                                   # a tiny image pixelated loses its digit
        probs[names.index("pixelate")] = 0.0
    probs /= probs.sum()

    applied = []
    first = names[int(rng.choice(len(names), p=probs))]
    if first != "none":
        out = DEFECTS[first](out, rng)
        applied.append(first)
        if rng.random() < SECOND_DEFECT_PROB:
            p2 = probs.copy()
            p2[names.index("none")] = 0.0
            p2[names.index(first)] = 0.0
            if p2.sum() > 0:
                second = names[int(rng.choice(len(names), p=p2 / p2.sum()))]
                out = DEFECTS[second](out, rng)
                applied.append(second)
    if not small and rng.random() < BLUR_PROB:
        out = _blur(out, rng)
        applied.append("blur")
    if rng.random() < NOISE_PROB:
        out = _noise(out, rng)
        applied.append("noise")
    return out, applied


def augment(img_bgr, rng):
    """One random variant of a raw BGR image, same shape and dtype."""
    return augment_with_info(img_bgr, rng)[0]

if __name__ == "__main__":
    img = cv2.imread(sys.argv[1], cv2.IMREAD_COLOR)
    if img is None:
        raise SystemExit(f"cannot read {sys.argv[1]}")
    rng = np.random.default_rng(0)
    T = 128
    short = {"occluder": "occ", "glare": "glare", "streaks": "streak",
             "pixelate": "pix", "rotate": "rot", "blur": "blur", "noise": "noise"}

    def tile(im, text):
        t = cv2.resize(im, (T, T), interpolation=cv2.INTER_NEAREST)
        band = np.full((16, T, 3), 255, np.uint8)
        cv2.putText(band, text, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1,
                    cv2.LINE_AA)
        return np.vstack([band, t])

    tiles = [tile(img, "original")]
    for _ in range(11):
        out, applied = augment_with_info(img, rng)
        tiles.append(tile(out, "+".join(short[a] for a in applied) or "light only"))
    grid = np.vstack([np.hstack(tiles[r * 4:(r + 1) * 4]) for r in range(3)])
    cv2.imwrite("augment_preview.png", grid)
    print("wrote augment_preview.png (top-left is the original; captions = defects added)")