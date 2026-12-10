"""OWNER: Member B (Color and shape).
Contract: segment(img_bgr: IMG_SIZE x IMG_SIZE x 3) -> (crop_bgr IMG_SIZE x IMG_SIZE x 3, mask uint8 IMG_SIZE x IMG_SIZE)
 - mask: 255 where red/blue sign border/body pixels are, else 0
 - crop: the sign region resized back to IMG_SIZE (falls back to whole image)
"""
"""
segment.py - extract sign masks from a (possibly occluded) traffic sign image.

Outputs (see SegResult):
  G         full geometric mask of the sign (hallucinated where occluded)
  inner     interior of G (ring removed) -> pictogram region
  V         soft validity weights in [0, 1] (how much to trust each pixel)
  gray_norm locally contrast-normalised gray image (undoes dark/bright overlays)
  ring_vis  visibility/trust per angular sector of the border ring

Classical methods only: chromaticity maps, Otsu, RANSAC circle/line fitting,
radial-coverage refinement, normalised convolution.  Deterministic (fixed seed).
"""
from itertools import combinations

import numpy as np
import cv2
from dataclasses import dataclass

S = 128                 # working resolution
SEED = 0
COLOR_FLOOR = 40        # min threshold on the 0..255 colour maps (stops Otsu fitting noise)
MIN_COLOR_AREA = 0.01   # fraction of the image the border colour must cover
N_SECTORS = 24
RING_FRAC = {"circle": 0.20, "triangle": 0.12}   # ring width as a fraction of r_eq

# Real triangular signs have rounded corners and are often not equilateral.
# The triangle fitter therefore measures support on the finite side segments
# (not infinite lines) and allows a relaxed side ratio.  The rendered G is a
# sharp-corner polygon approximation of the rounded physical sign.
TRIANGLE_MAX_SIDE_RATIO = 2.5
TRIANGLE_SUPPORT_TOL = 2.5
TRIANGLE_MIN_AREA_FRAC = 0.035
TRIANGLE_MAX_AREA_FRAC = 0.75
TRIANGLE_MIN_SIDE_COVERAGE = 0.08
TRIANGLE_MIN_SIDE_POINTS = 20
TRIANGLE_MIN_SIDE_BALANCE = 0.30


@dataclass
class SegResult:
    shape: str
    color: str
    G: np.ndarray
    inner: np.ndarray
    V: np.ndarray
    gray_norm: np.ndarray
    ring_vis: np.ndarray
    model: dict
    confidence: float
    img: np.ndarray


# ----------------------------------------------------------------------------
# Step 1: illumination-robust colour maps
# ----------------------------------------------------------------------------
def color_maps(bgr):
    """Redness / blueness from chromaticity (colour divided by total intensity).
    A dark translucent overlay scales R, G, B together, so these ratios barely move."""
    f = bgr.astype(np.float32) + 1.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    s = r + g + b
    red = np.clip(np.minimum(r - g, r - b) / s, 0, 1)
    blue = np.clip((b - np.maximum(r, g)) / s, 0, 1)
    k = (0, 0)
    return cv2.GaussianBlur(red, k, 1.0), cv2.GaussianBlur(blue, k, 1.0)


def binarize(cmap):
    """Adaptive threshold (Otsu) with a floor, then light cleanup."""
    u8 = (np.clip(cmap, 0, 1) * 255).astype(np.uint8)
    t, _ = cv2.threshold(u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    t = max(t, COLOR_FLOOR)
    m = (u8 > t).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] >= 25:
            keep[lab == i] = 1
    return keep


def boundary_points(mask):
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = [c[:, 0, :] for c in cnts if len(c) >= 20]
    return np.vstack(pts).astype(np.float32) if pts else np.zeros((0, 2), np.float32)


# ----------------------------------------------------------------------------
# Step 2a: robust circle fit (RANSAC + angular coverage score)
# ----------------------------------------------------------------------------
def _circle_from_3(p):
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-6:
        return None
    a, b, c = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    ux = (a * (y2 - y3) + b * (y3 - y1) + c * (y1 - y2)) / d
    uy = (a * (x3 - x2) + b * (x1 - x3) + c * (x2 - x1)) / d
    return ux, uy, float(np.hypot(x1 - ux, y1 - uy))


def _kasa(pts):
    """Least-squares circle through points (algebraic fit)."""
    A = np.c_[2 * pts[:, 0], 2 * pts[:, 1], np.ones(len(pts))]
    b = (pts ** 2).sum(1)
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r2 = c + cx * cx + cy * cy
    return cx, cy, float(np.sqrt(max(r2, 1e-6)))


def fit_circle(pts, iters=300, tol=2.0):
    rng = np.random.default_rng(SEED)
    n = len(pts)
    best, best_score = None, -1e9
    for _ in range(iters):
        c = _circle_from_3(pts[rng.choice(n, 3, replace=False)])
        if c is None:
            continue
        cx, cy, r = c
        if not (0.2 * S < r < 0.75 * S):
            continue
        d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
        inl = d < tol
        k = int(inl.sum())
        if k < 15:
            continue
        ang = np.arctan2(pts[inl, 1] - cy, pts[inl, 0] - cx)
        bins = np.unique(((ang + np.pi) / (2 * np.pi) * 36).astype(int) % 36).size
        score = bins + 0.05 * k - 20.0 * np.hypot(cx - S / 2, cy - S / 2) / S
        if score > best_score:
            best_score, best = score, (cx, cy, r, inl, bins)
    if best is None:
        return None
    cx, cy, r, inl, bins = best
    cx, cy, r = _kasa(pts[inl])
    d = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - r)
    inl = d < tol
    return {"type": "circle", "c": (cx, cy), "r": r,
            "frac": float(inl.mean()), "cov": bins / 36.0}


# ----------------------------------------------------------------------------
# Step 2b: robust triangle fit (multi-line RANSAC + plausible triple search)
# ----------------------------------------------------------------------------
def _fit_line(pts, rng, iters=150, tol=1.5, min_span=0.25 * S):
    n = len(pts)
    if n < 10:
        return None
    best, bi = 0, None
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        p, q = pts[i], pts[j]
        dv = q - p
        L = float(np.hypot(*dv))
        if L < 8:
            continue
        u = dv / L
        nrm = np.array([-u[1], u[0]])
        inl = np.abs((pts - p) @ nrm) < tol
        k = int(inl.sum())
        if k <= best:
            continue
        t = (pts[inl] - p) @ u
        if t.max() - t.min() < min_span:
            continue
        best, bi = k, inl
    if bi is None:
        return None
    vx, vy, x0, y0 = cv2.fitLine(pts[bi].astype(np.float32), cv2.DIST_L2, 0, 0.01, 0.01).ravel()
    return (np.array([x0, y0]), np.array([vx, vy])), bi


def _intersect(l1, l2):
    (p1, d1), (p2, d2) = l1, l2
    A = np.array([d1, -d2]).T
    if abs(np.linalg.det(A)) < 1e-3:
        return None
    t = np.linalg.solve(A, p2 - p1)
    return p1 + t[0] * d1


def _point_segment_distance(pts, a, b):
    """Distance from every point to the finite segment a-b."""
    ab = b - a
    denom = float(ab @ ab)
    if denom < 1e-9:
        return np.linalg.norm(pts - a, axis=1)
    t = np.clip(((pts - a) @ ab) / denom, 0.0, 1.0)
    projected = a + t[:, None] * ab
    return np.linalg.norm(pts - projected, axis=1)


def _line_angle(line):
    _, direction = line
    return float(np.arctan2(direction[1], direction[0]) % np.pi)


def _lines_are_similar(line_a, line_b, angle_tol=0.12, offset_tol=2.5):
    delta = abs(_line_angle(line_a) - _line_angle(line_b))
    delta = min(delta, np.pi - delta)
    if delta > angle_tol:
        return False
    p, u = line_a
    q, _ = line_b
    normal = np.array([-u[1], u[0]])
    return abs(float((q - p) @ normal)) < offset_tol


def _triangle_candidate_lines(pts, max_lines=8, tol=2.0):
    """Collect distinct RANSAC lines, including non-triangle clutter.

    The old fitter stopped after three lines, so a strong red roof stripe could
    occupy one slot and make the real triangle impossible.  Here the extra
    candidates let the triple search reject the clutter line.
    """
    rng = np.random.default_rng(SEED)
    remaining = pts.copy()
    lines = []
    for _ in range(max_lines):
        res = _fit_line(remaining, rng)
        if res is None:
            break
        line, _ = res
        p, u = line
        normal = np.array([-u[1], u[0]])
        near_all = np.abs((pts - p) @ normal) < tol
        near_remaining = np.abs((remaining - p) @ normal) < tol
        if int(near_all.sum()) < 15:
            break
        if not any(_lines_are_similar(line, other) for other in lines):
            lines.append(line)
        remaining = remaining[~near_remaining]
        if len(remaining) < 12:
            break
    return lines


def fit_triangle(pts):
    """Fit a triangle to boundary points.

    Real signs have rounded corners and are often not equilateral.  Support is
    measured on finite side segments rather than infinite lines, the side ratio
    is allowed up to TRIANGLE_MAX_SIDE_RATIO, and all plausible RANSAC-line
    triples are scored.  This keeps a red roof stripe from forcing a bad fit and
    gives a real corner tolerance instead of requiring sharp corners.
    """
    if len(pts) < 30:
        return None
    lines = _triangle_candidate_lines(pts, max_lines=8)
    if len(lines) < 3:
        return None

    n = len(pts)
    best = None
    best_score = -1.0
    for idx in combinations(range(len(lines)), 3):
        l1, l2, l3 = (lines[i] for i in idx)
        v1, v2, v3 = _intersect(l1, l2), _intersect(l2, l3), _intersect(l3, l1)
        if v1 is None or v2 is None or v3 is None:
            continue

        V = np.array([v1, v2, v3], dtype=np.float64)
        sides = np.array([np.linalg.norm(V[i] - V[(i + 1) % 3]) for i in range(3)])
        if sides.min() < 10:
            continue
        if sides.max() / max(sides.min(), 1e-6) > TRIANGLE_MAX_SIDE_RATIO:
            continue

        e1, e2 = V[1] - V[0], V[2] - V[0]
        area = 0.5 * abs(float(e1[0] * e2[1] - e1[1] * e2[0]))
        if not (TRIANGLE_MIN_AREA_FRAC * S * S < area < TRIANGLE_MAX_AREA_FRAC * S * S):
            continue
        if (V < -0.15 * S).any() or (V > 1.15 * S).any():
            continue

        side_distances = [
            _point_segment_distance(pts, V[i], V[(i + 1) % 3])
            for i in range(3)
        ]
        min_distance = np.minimum(
            np.minimum(side_distances[0], side_distances[1]), side_distances[2]
        )
        frac = float((min_distance < TRIANGLE_SUPPORT_TOL).mean())
        if frac < 0.35:
            continue

        side_counts = [
            int((distance < TRIANGLE_SUPPORT_TOL).sum())
            for distance in side_distances
        ]
        # All three sides must have real support.  This rejects small triangles
        # fitted to a few fragments of a circular/occluded border.
        if min(side_counts) < max(TRIANGLE_MIN_SIDE_POINTS, TRIANGLE_MIN_SIDE_COVERAGE * n):
            continue
        if min(side_counts) / max(max(side_counts), 1) < TRIANGLE_MIN_SIDE_BALANCE:
            continue
        coverage = float(np.mean([
            min(count / max(TRIANGLE_MIN_SIDE_COVERAGE * n, 1.0), 1.0)
            for count in side_counts
        ]))
        if coverage < 0.5:
            continue

        score = frac * (0.5 + 0.5 * coverage)
        if score > best_score:
            center = V.mean(0)
            order = np.argsort(np.arctan2(V[:, 1] - center[1], V[:, 0] - center[0]))
            V = V[order]
            best = {
                "type": "triangle",
                "c": tuple(V.mean(0)),
                "verts": V.astype(np.float32),
                "frac": frac,
                "cov": coverage,
                "side_counts": side_counts,
            }
            best_score = score

    return best


# ----------------------------------------------------------------------------
# Step 3: snap the model to the OUTER edge of the border colour
# ----------------------------------------------------------------------------
def _perimeter(model, scale, n=180):
    cx, cy = model["c"]
    if model["type"] == "circle":
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        return np.c_[cx + scale * model["r"] * np.cos(t), cy + scale * model["r"] * np.sin(t)]
    V = model["verts"]
    C = V.mean(0)
    V2 = C + scale * (V - C)
    ts = np.linspace(0, 1, n // 3, endpoint=False)[:, None]
    return np.vstack([V2[i] + (V2[(i + 1) % 3] - V2[i]) * ts for i in range(3)])


def refine_scale(model, cmask):
    """Border colour coverage along the model perimeter at several scales.
    Start at the best-covered scale and walk outward while coverage stays high."""
    scales = np.linspace(0.75, 1.35, 31)
    cov = []
    for s in scales:
        p = _perimeter(model, s).round().astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < S) & (p[:, 1] >= 0) & (p[:, 1] < S)
        cov.append(cmask[p[ok, 1], p[ok, 0]].mean() if ok.sum() > 10 else 0.0)
    cov = np.array(cov)
    if cov.max() < 0.05:
        return 1.0
    i = int(cov.argmax())
    thr = 0.5 * cov.max()
    while i + 1 < len(scales) and cov[i + 1] >= thr:
        i += 1
    return float(scales[i])


def apply_scale(model, s):
    m = dict(model)
    if m["type"] == "circle":
        m["r"] = m["r"] * s
    else:
        C = m["verts"].mean(0)
        m["verts"] = C + s * (m["verts"] - C)
    return m


def render_G(model):
    G = np.zeros((S, S), np.uint8)
    if model["type"] == "circle":
        cx, cy = model["c"]
        cv2.circle(G, (int(round(cx)), int(round(cy))), int(round(model["r"])), 1, -1)
    else:
        cv2.fillConvexPoly(G, model["verts"].round().astype(np.int32), 1)
    return G


# ----------------------------------------------------------------------------
# Step 4: validity from the border ring (uniform colour -> any change = occluder)
# ----------------------------------------------------------------------------
def ring_validity(img, G, inner, cmask, center):
    cx, cy = center
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2].astype(np.float32) / 255.0
    ring = (G > 0) & (inner == 0)
    ys, xs = np.nonzero(ring)
    ang = np.arctan2(ys - cy, xs - cx)
    k = (((ang + np.pi) / (2 * np.pi)) * N_SECTORS).astype(int) % N_SECTORS
    colored = cmask[ys, xs] > 0
    vals = v[ys, xs]
    vis = np.zeros(N_SECTORS, np.float32)
    med = np.zeros(N_SECTORS, np.float32)
    for i in range(N_SECTORS):
        sel = k == i
        if sel.sum() < 5:
            continue
        c = sel & colored
        vis[i] = c.sum() / sel.sum()
        if c.sum() >= 3:
            med[i] = np.median(vals[c])
    vis_n = np.clip(vis / max(np.percentile(vis, 90), 1e-6), 0, 1)
    good = vis_n > 0.5
    ref = np.percentile(med[good], 80) if good.any() else 1.0
    gain = med / max(ref, 1e-6)
    w = vis_n * np.clip((gain - 0.35) / 0.45, 0, 1)        # dark overlay -> low gain
    # per-pixel weights: interpolate the sector weights over angle (wedge assumption)
    centers = (np.arange(N_SECTORS) + 0.5) / N_SECTORS * 2 * np.pi - np.pi
    yy, xx = np.mgrid[0:S, 0:S]
    a = np.arctan2(yy - cy, xx - cx)
    Vmap = np.interp(a.ravel(), centers, w, period=2 * np.pi).reshape(S, S).astype(np.float32)
    Vmap = cv2.GaussianBlur(Vmap, (0, 0), 1.5) * G
    return Vmap, w


# ----------------------------------------------------------------------------
# Step 5: local contrast normalisation inside G (normalised convolution)
# ----------------------------------------------------------------------------
def local_norm(gray, W, sigma):
    gray = gray.astype(np.float32) / 255.0
    W = W.astype(np.float32)
    k = (0, 0)
    den = cv2.GaussianBlur(W, k, sigma) + 1e-6
    mu = cv2.GaussianBlur(gray * W, k, sigma) / den
    var = cv2.GaussianBlur(((gray - mu) ** 2) * W, k, sigma) / den
    out = (gray - mu) / np.sqrt(var + 1e-3)
    return np.clip(0.5 + 0.25 * out, 0, 1).astype(np.float32) * W


# ----------------------------------------------------------------------------
# Pipeline
# ----------------------------------------------------------------------------
def _fallback(img, color="unknown"):
    model = {"type": "circle", "c": (S / 2, S / 2), "r": 0.45 * S, "frac": 0.0, "cov": 0.0}
    return _finish(img, model, np.zeros((S, S), np.uint8), color, "fallback", 0.0)


def _finish(img, model, cmask, color, shape, conf):
    G = render_G(model)
    r_eq = np.sqrt(G.sum() / np.pi)
    dist = cv2.distanceTransform(G, cv2.DIST_L2, 3)
    ringw = RING_FRAC["circle" if model["type"] == "circle" else "triangle"] * r_eq
    inner = ((dist > ringw) & (G > 0)).astype(np.uint8)
    if shape == "fallback":
        V = G.astype(np.float32)
        w = np.ones(N_SECTORS, np.float32)
    else:
        V, w = ring_validity(img, G, inner, cmask, model["c"])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gn = local_norm(gray, G, sigma=max(r_eq / 3.0, 3.0))
    return SegResult(shape, color, G, inner, V, gn, w, model, float(conf), img)


def segment(bgr):
    img = cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)
    red, blue = color_maps(img)
    mr, mb = binarize(red), binarize(blue)
    color, cmask = ("red", mr) if mr.sum() >= mb.sum() else ("blue", mb)
    if cmask.sum() < MIN_COLOR_AREA * S * S:
        return _fallback(img)
    pts = boundary_points(cmask)
    if len(pts) < 30:
        return _fallback(img, color)
    cands = [m for m in (fit_circle(pts), fit_triangle(pts)) if m is not None]
    if not cands:
        return _fallback(img, color)
    for m in cands:                       # small bias towards circles on ties
        m["rank"] = m["frac"] * (0.5 + 0.5 * m["cov"]) + (0.03 if m["type"] == "circle" else 0.0)
    model = max(cands, key=lambda m: m["rank"])
    if model["frac"] < 0.35:
        return _fallback(img, color)
    s = refine_scale(model, cmask)
    model = apply_scale(model, s)
    return _finish(img, model, cmask, color, model["type"], model["frac"] * model["cov"])


def debug_overlay(res):
    """BGR visualisation: G contour (green), inner (blue tint), low validity (red tint)."""
    out = res.img.copy().astype(np.float32)
    out[..., 0] += 60 * res.inner
    out[..., 2] += 120 * (1 - res.V) * res.G
    out = np.clip(out, 0, 255).astype(np.uint8)
    cnts, _ = cv2.findContours(res.G, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(out, cnts, -1, (0, 255, 0), 1)
    return out


if __name__ == "__main__":
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    for f in sorted(os.listdir(a.input_dir)):
        if not f.endswith(".png"):
            continue
        im = cv2.imread(os.path.join(a.input_dir, f), cv2.IMREAD_COLOR)
        if im is None:
            continue
        r = segment(im)
        cv2.imwrite(os.path.join(a.out_dir, f), cv2.resize(debug_overlay(r), (256, 256), interpolation=cv2.INTER_NEAREST))
        print(f, r.shape, r.color, round(r.confidence, 2))