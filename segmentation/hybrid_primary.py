"""Primary stage: fit central colour blobs; fall back when unsure."""
from __future__ import annotations

import cv2
import numpy as np
from skimage.filters import threshold_otsu
from skimage.measure import label, regionprops

from hybrid_common import (S, as_bgr128, fallback_result, finish_result,
                           kasa_circle, plausible_geometry, render_circle,
                           render_triangle)

# Thresholds for the primary fitter.
COLOR_FLOOR = 40 / 255                  # minimum chromaticity, applied under Otsu's threshold
MIN_BLOB_AREA = 25                      # ignore connected components smaller than 25 px
MAX_BLOB_DIST = 0.5 * S                 # keep blobs within half the image of the centre
MIN_CONF = 0.25                         # confidence below 0.25 -> report a fallback

# Geometry and fit-quality gates used inside _fit.
MIN_OUTLINE_POINTS = 30                 # need enough contour points to fit anything
MIN_HULL_POINTS = 20                    # ... and enough lying exactly on the hull
HULL_TOLERANCE = 1.5                    # px: distance from contour point to hull edge
MIN_CIRCLE_R = 0.15 * S                 # plausible circle radius range
MAX_CIRCLE_R = 0.75 * S
MIN_TRI_AREA = 0.035 * S * S            # plausible triangle area range
MAX_TRI_AREA = 0.75 * S * S
CIRCLE_TIE_BIAS = 0.01                  # small residual advantage for circles
MIN_SHAPE_AREA = 0.04                   # fraction of S*S
MAX_SHAPE_AREA = 0.90
MAX_CENTRE_DIST = 0.30 * S
RESIDUAL_PENALTY = 10.0                 # confidence drops to 0 at 10% fit residual


def _colour_mask(img):
    """Pick the colour with the largest Otsu-thresholded blob.

    Redness and blueness are computed as channel excess over the sum of all
    channels (with +1 to avoid division by zero). Each score is thresholded
    at the higher of Otsu's value and ``COLOR_FLOOR``; the colour producing
    more foreground pixels wins.

    Args:
        img: S x S BGR image.

    Returns:
        Tuple ``(colour_name, binary_mask)``.
    """
    b, g, r = cv2.split(img.astype(np.float32) + 1.0)
    s = r + g + b
    maps = {"red": np.minimum(r - g, r - b) / s,
            "blue": (b - np.maximum(r, g)) / s}
    best = None
    for name, m in maps.items():
        m = np.clip(m, 0, 1)
        mask = m > max(threshold_otsu(m), COLOR_FLOOR)
        if best is None or mask.sum() > best[1].sum():
            best = (name, mask)
    return best


def _segment_distances(p, starts, ends):
    """Compute distances from points to line segments, vectorised.

    Args:
        p: (N, 2) query points ``(x, y)``.
        starts: (M, 2) segment start points.
        ends: (M, 2) segment end points.

    Returns:
        Float64 array of shape (M, N): entry ``[i, j]`` is the distance from
        point ``j`` to segment ``i``. A 1e-9 denominator floor avoids division
        by zero for zero-length segments.
    """
    p = np.asarray(p, dtype=np.float64)
    starts = np.asarray(starts, dtype=np.float64)
    ends = np.asarray(ends, dtype=np.float64)
    ab = ends - starts
    ap = p[None, :, :] - starts[:, None, :]
    denom = np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-9)
    t = np.clip(np.einsum("ijk,ik->ij", ap, ab) / denom[:, None], 0.0, 1.0)
    closest = starts[:, None, :] + t[..., None] * ab[:, None, :]
    return np.linalg.norm(p[None, :, :] - closest, axis=-1)


def _side_distance(p, tri):
    """Distance from each point to the nearest side of a triangle.

    Args:
        p: (N, 2) query points.
        tri: (3, 2) triangle vertices in cyclic order.

    Returns:
        Float array of length N with the minimum distance to any side.
    """
    d = _segment_distances(p, tri, np.roll(tri, -1, axis=0))
    return d.min(axis=0)


def _hull_distance(pts, hull):
    """Distance from each contour point to the nearest convex-hull edge.

    Points close to a hull edge belong to the true sign outline; points
    farther away are cuts made by occluders.

    Args:
        pts: (N, 2) contour points.
        hull: Hull contour, either (M, 1, 2) from OpenCV or (M, 2).

    Returns:
        Float array of length N with one distance per point.
    """
    h = hull[:, 0, :].astype(np.float64) if hull.ndim == 3 else hull.astype(np.float64)
    return _segment_distances(pts, h, np.roll(h, -1, axis=0)).min(axis=0)


def _fit(blob):
    """Fit a circle and a triangle to one colour blob, keeping the better fit.

    Only contour points lying on the convex hull are used as outline evidence.
    Each shape is scored by the RMS residual of those points, normalised by
    radius (circle) or by ``sqrt(area)`` (triangle); candidates outside the
    plausible size/centre ranges are discarded. Confidence combines the
    fraction of hull points retained with ``1 - 10 * residual``.

    Args:
        blob: Binary mask of one connected colour region.

    Returns:
        Tuple ``(shape, model, G, confidence)``, or None if there are too few
        outline points or neither shape is plausible. ``model`` includes the
        fitted geometry plus ``frac`` (confidence) and ``cov`` (coverage).
    """
    cnts, _ = cv2.findContours(blob.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_NONE)
    pts = np.vstack([c[:, 0, :] for c in cnts]).astype(np.float32)
    if len(pts) < MIN_OUTLINE_POINTS:
        return None
    hull = cv2.convexHull(pts)
    # True outline points lie on the hull; occluder cuts do not.
    on_hull = _hull_distance(pts, hull) < HULL_TOLERANCE
    out = pts[on_hull].astype(np.float64)
    if len(out) < MIN_HULL_POINTS:
        return None
    coverage = min(len(out) / max(cv2.arcLength(hull, True), 1.0), 1.0)

    cx, cy, r = kasa_circle(out)
    res_c = np.sqrt(np.mean((np.hypot(out[:, 0] - cx, out[:, 1] - cy) - r) ** 2)) / r
    if not (MIN_CIRCLE_R < r < MAX_CIRCLE_R):
        res_c = np.inf

    tri_area, tri = cv2.minEnclosingTriangle(hull)
    tri = tri[:, 0, :].astype(np.float64) if tri.ndim == 3 else tri.astype(np.float64)
    res_t = np.sqrt(np.mean(_side_distance(out, tri) ** 2)) / max(np.sqrt(tri_area), 1e-6)
    if not (MIN_TRI_AREA < tri_area < MAX_TRI_AREA):
        res_t = np.inf
    if np.isinf(res_c) and np.isinf(res_t):
        return None

    if res_c <= res_t + CIRCLE_TIE_BIAS:                        # slight bias to circle
        G = render_circle(cx, cy, r)
        shape, res, c = "circle", res_c, (cx, cy)
        model = {"type": "circle", "c": c, "r": r}
    else:
        G = render_triangle(tri)
        shape, res, c = "triangle", res_t, tuple(tri.mean(0))
        model = {"type": "triangle", "c": c, "verts": tri.astype(np.float32)}

    area_frac = G.sum() / S ** 2
    centre_distance = np.hypot(c[0] - S / 2, c[1] - S / 2)
    if not plausible_geometry(area_frac, centre_distance,
                              min_area=MIN_SHAPE_AREA, max_area=MAX_SHAPE_AREA,
                              max_centre_dist=MAX_CENTRE_DIST):
        return None
    # Outline support x fit quality; a 10% residual drives confidence to zero.
    conf = coverage * max(0.0, 1.0 - RESIDUAL_PENALTY * res)
    model.update(frac=conf, cov=coverage)
    return shape, model, G, conf


def _run(img):
    """Segment the dominant central colour blob, or fall back if unsure.

    A colour mask must cover at least 1% of the image before components are
    considered. Components are scored by area divided by ``1 + distance /
    (0.25*S)``, so large central blobs win. Both the union of all central
    components and the best single component are fitted; the higher-confidence
    result is used.

    Args:
        img: S x S BGR image.

    Returns:
        SegResult from the best fit, or a centred disk with shape="fallback"
        and confidence 0.0 when no fit reaches ``MIN_CONF``.
    """
    color, mask = _colour_mask(img)
    best = None
    # 1% of the image: below this the colour mask is probably noise.
    if mask.sum() >= 0.01 * S * S:
        labels = label(mask)
        comps = [p for p in regionprops(labels)
                 if p.area >= MIN_BLOB_AREA
                 and np.hypot(p.centroid[1] - S / 2, p.centroid[0] - S / 2) < MAX_BLOB_DIST]
        if comps:
            # Area/distance score with a 0.25*S length scale: a blob twice as
            # far from centre needs roughly twice the area to win.
            seed = max(comps, key=lambda p: p.area / (
                1 + np.hypot(p.centroid[1] - S / 2, p.centroid[0] - S / 2) / (0.25 * S)))
            # Try all central blobs, then the seed blob on its own.
            cands = [np.isin(labels, [p.label for p in comps]), labels == seed.label]
            fits = [f for f in (_fit(c) for c in cands) if f is not None]
            if fits:
                best = max(fits, key=lambda f: f[3])

    if best is None or best[3] < MIN_CONF:
        # 45% of S is a typical sign radius; it keeps downstream code working.
        model = {"type": "circle", "c": (S / 2, S / 2), "r": 0.45 * S,
                 "frac": 0.0, "cov": 0.0}
        return fallback_result(img, colour=color if mask.any() else "unknown",
                               cmask=mask, model=model, uniform_validity=True)

    shape, model, G, conf = best
    return finish_result(img, color, G, mask, shape, model, conf,
                         uniform_validity=True)


def analyze(bgr):
    """Run the primary fitter on an image of arbitrary size.

    Args:
        bgr: Input image in BGR order, any size; resized to S x S internally.

    Returns:
        SegResult from :func:`_run`, with V set to the full shape mask and a
        uniform sector-validity map (the hull stages refine V further).
    """
    return _run(as_bgr128(bgr))
