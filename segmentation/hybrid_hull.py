"""Colour masks, convex hulls and shape guesses for the hybrid pipeline.

These functions only *locate* a sign. :func:`analyze` turns a location into a
raw-hull segmentation, while :mod:`hybrid_fit` uses :func:`locate` as the
starting point for fitting ideal geometry.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from hybrid_common import (S, as_bgr128, boundary_support,
                           confidence_from_support_fill, fallback_result,
                           finish_result, kasa_circle, render_circle,
                           render_triangle)

# Chromaticity thresholds are on the 0..255 scale. The loose floor admits
# faded borders; the stricter one is used only if the loose mask is tiny.
REFERENCE_FLOOR = 25
STRICT_FLOOR = 40
# (minimum saturation, minimum value) for the HSV branch of the colour mask.
REFERENCE_HSV = {"red": (60, 30), "blue": (45, 30)}
COMPONENT_MIN_AREA = 15                 # drop connected components smaller than 15 px
MAX_COMPONENT_CENTRE_DIST = 0.42        # centroid <=42% of S from the crop centre
ROI_RADIUS = 0.47                       # ignore anything outside a 47%-of-S circle
MIN_REFERENCE_AREA = 0.01               # >=1% of S*S colour pixels before trusting the mask

# Hull acceptance and scoring.
MIN_HULL_AREA = 0.04                    # >=4% of S*S: reject noise-sized hulls
MAX_HULL_AREA = 0.90                    # <=90%: reject near-full-image hulls
MAX_SHAPE_CENTRE_DIST = 0.30            # hull centroid <=30% of S from centre
MIN_BOUNDARY_SUPPORT = 0.15             # >=15% of the hull edge must touch colour
CIRCLE_BIAS = 0.02                      # tiny tie-break when circle/triangle scores are close
FILL_WEIGHT = 0.75                      # 75% of shape score from hull fill ...
SUPPORT_WEIGHT = 0.25                   # ... and 25% from boundary colour support


def chroma_scores(bgr):
    """Compute continuous redness and blueness scores in [0, 1].

    Each score is one channel's excess over the other two divided by their
    sum; adding 1 to every channel avoids division by zero on black pixels.

    Args:
        bgr: Input image of any size.

    Returns:
        Tuple ``(red, blue)`` of float arrays shaped like ``bgr[..., 0]``.
    """
    f = bgr.astype(np.float32) + 1.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    total = r + g + b
    red = np.clip(np.minimum(r - g, r - b) / total, 0, 1)
    blue = np.clip((b - np.maximum(r, g)) / total, 0, 1)
    return red, blue


def colour_maps(bgr, floor=REFERENCE_FLOOR):
    """Threshold the chromaticity scores into red and blue masks.

    Args:
        bgr: Input image of any size.
        floor: Score threshold on the 0..255 scale (25 by default).

    Returns:
        Tuple ``(red_mask, blue_mask)`` of uint8 masks shaped like the input.
    """
    red, blue = chroma_scores(bgr)
    return ((red > floor / 255.0).astype(np.uint8),
            (blue > floor / 255.0).astype(np.uint8))


def hsv_colour_mask(bgr, colour):
    """Build a permissive HSV mask for one sign-border colour.

    Red spans both ends of the hue circle (<=12 or >=168 on OpenCV's 0..179
    scale); blue uses 95..135. Saturation and value floors come from
    ``REFERENCE_HSV``.

    Args:
        bgr: Input image of any size.
        colour: "red" or "blue".

    Returns:
        uint8 mask of pixels plausibly belonging to that colour.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    min_s, min_v = REFERENCE_HSV[colour]
    if colour == "red":
        return (((h <= 12) | (h >= 168)) & (s >= min_s) & (v >= min_v)).astype(np.uint8)
    return ((h >= 95) & (h <= 135) & (s >= min_s) & (v >= min_v)).astype(np.uint8)


def clean_central(mask, component_min_area=COMPONENT_MIN_AREA,
                  max_centre_distance=MAX_COMPONENT_CENTRE_DIST,
                  roi_radius=ROI_RADIUS):
    """Keep only sizeable, central blobs of a colour mask.

    The input is assumed to be a tight crop around one sign, so distant
    blobs are treated as noise. A 5x5 close bridges small gaps and a 3x3
    open removes specks before connected components are filtered.

    Args:
        mask: Binary colour mask.
        component_min_area: Minimum component area in pixels.
        max_centre_distance: Maximum centroid distance from the image centre,
            as a fraction of S.
        roi_radius: Radius of the central circular ROI, as a fraction of S.

    Returns:
        uint8 mask of retained pixels.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    # 5x5 close fills small holes; 3x3 open drops single-pixel noise.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    kept = np.zeros_like(mask)
    for index in range(1, count):
        cx, cy = centroids[index]
        if stats[index, cv2.CC_STAT_AREA] < component_min_area:
            continue
        if np.hypot(cx - S / 2, cy - S / 2) > max_centre_distance * S:
            continue
        kept[labels == index] = 1
    roi = np.zeros_like(mask)
    cv2.circle(roi, (S // 2, S // 2), int(round(roi_radius * S)), 1, -1)
    return kept & roi


def reference_colour_mask(bgr128, colour, floor=REFERENCE_FLOOR,
                          strict_floor=STRICT_FLOOR):
    """Build the colour mask shared by the segmenter and the audit code.

    Combines chromaticity (``colour_maps``) and HSV masks, then keeps only
    central blobs. If fewer than ``MIN_REFERENCE_AREA`` pixels survive, it
    retries with the stricter chromaticity floor alone.

    Args:
        bgr128: S x S BGR image.
        colour: "red" or "blue".
        floor: Loose chromaticity floor on the 0..255 scale.
        strict_floor: Backup floor used when the loose mask is too small.

    Returns:
        uint8 mask of border-colour pixels.
    """
    chroma = colour_maps(bgr128, floor)[0 if colour == "red" else 1]
    mask = clean_central(chroma | hsv_colour_mask(bgr128, colour))
    if mask.sum() < MIN_REFERENCE_AREA * S * S:        # very faded: strict map as backup
        backup = colour_maps(bgr128, strict_floor)[0 if colour == "red" else 1]
        mask = clean_central(backup)
    return mask


def hull_of(mask):
    """Fill the convex hull of every foreground pixel in ``mask``.

    Args:
        mask: Binary mask, typically a colour support mask.

    Returns:
        uint8 mask of shape (S, S) with 1 inside the convex hull, or an
        empty mask when there are no foreground pixels.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros_like(mask)
    points = np.vstack([contour[:, 0, :] for contour in contours])
    hull_points = cv2.convexHull(points).astype(np.int32)
    out = np.zeros_like(mask)
    cv2.fillConvexPoly(out, hull_points, 1)
    return out


def hull_outline(hull_mask):
    """Extract dense boundary points of a filled mask.

    Args:
        hull_mask: Binary mask, normally from :func:`hull_of`.

    Returns:
        Float32 array of shape (N, 2) holding ``(x, y)`` contour points, or
        shape (0, 2) when the mask is empty.
    """
    contours, _ = cv2.findContours((hull_mask > 0).astype(np.uint8),
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return np.zeros((0, 2), np.float32)
    return np.vstack([contour[:, 0, :] for contour in contours]).astype(np.float32)


def decision_score(fit, hull_area, support, support_weight=None):
    """Rank a shape by how well it covers the hull.

    Fill (hull area / shape area) carries 75% of the score; colour support
    carries the remaining 25%. Shapes more than 2% larger than the hull are
    penalised so an oversized outline cannot win on fill alone.

    Args:
        fit: Dict with at least an ``"area"`` key (pixels in the shape).
        hull_area: Number of foreground pixels in the hull.
        support: Fraction of the shape boundary on sign colour.
        support_weight: Override for the 0.25 support weight.

    Returns:
        Scalar score; higher is better.
    """
    support_weight = SUPPORT_WEIGHT if support_weight is None else support_weight
    fill = float(hull_area) / max(fit["area"], 1.0)
    # Shape may be up to 2% smaller than the hull; beyond that, penalise 0.8
    # points per unit of overfill so oversized shapes cannot score well.
    overfill = max(0.0, fill - 1.02)
    score = (FILL_WEIGHT * min(fill, 1.0) - 0.8 * overfill
             + support_weight * support)
    return float(score)


def _best_circle(hull_mask, near):
    """Fit a circle to a hull and refine its radius on colour support.

    Starts from the minimum enclosing circle, then tries radii 0.96..1.06
    times that value in 1% steps. The winner maximises boundary colour
    support minus ``0.015 * abs(scale - 1)``, so ties favour the base radius.

    Args:
        hull_mask: Filled hull mask.
        near: Dilated colour mask used for boundary support.

    Returns:
        Dict with ``type``, ``c``, ``r``, ``support``, ``area``, ``fill`` and
        ``score``, or None when fewer than 10 outline points are available or
        the enclosing radius is below 12% of S.
    """
    points = hull_outline(hull_mask)
    if len(points) < 10:
        return None
    hull_area = int(np.count_nonzero(hull_mask))
    (cx0, cy0), r0 = cv2.minEnclosingCircle(points)
    if r0 < 0.12 * S:
        return None

    # Seed the search from both the enclosing circle (robust to outliers) and
    # a clipped Kåsa circle (the min enclosing circle inflates around stray
    # border pixels, which can push an otherwise-round sign outside the
    # painted ring and score too low to beat a spurious triangle). The Kåsa
    # seed carries a small penalty so it only wins when clearly superior --
    # otherwise a Kåsa fit to a triangle outline can steal the decision from a
    # genuine triangle.
    cxk, cyk, rk = kasa_circle(points)
    rk = float(np.clip(rk, 0.85 * r0, 1.20 * r0))
    KASA_PENALTY = 0.05

    best = None
    best_refine = -np.inf
    best_base_area = 0.0
    best_is_kasa = False
    # 0.96..1.06 in 1% steps; the +0.001 stop makes np.arange include 1.06.
    for cx, cy, rbase, is_kasa in ((cx0, cy0, r0, False), (cxk, cyk, rk, True)):
        base_area = float(render_circle(cx, cy, rbase).sum())
        for scale in np.arange(0.96, 1.061, 0.01):
            G = render_circle(cx, cy, max(1.0, rbase * scale))
            support = boundary_support(G, near)
            # Small tie-break in favour of the unscaled enclosing circle.
            refine = support - 0.015 * abs(scale - 1.0)
            if refine > best_refine:
                best_refine = refine
                best = {"type": "circle", "c": (cx, cy), "r": max(1.0, rbase * scale),
                        "support": support, "area": float(G.sum())}
                best_base_area = base_area
                best_is_kasa = is_kasa
    best["fill"] = float(hull_area) / max(best["area"], 1.0)
    score = decision_score({"area": best_base_area}, hull_area, best["support"])
    if best_is_kasa:
        score -= KASA_PENALTY
    best["score"] = score
    return best


def _best_triangle(hull_mask, near):
    """Fit a triangle to a hull and refine its size on colour support.

    Starts from ``cv2.minEnclosingTriangle``, then scales the vertices about
    their centroid from 0.95 to 1.08 in 1% steps and keeps the version whose
    boundary has the best colour support (with the same small scale penalty
    as :func:`_best_circle`).

    Args:
        hull_mask: Filled hull mask.
        near: Dilated colour mask used for boundary support.

    Returns:
        Dict with ``type``, ``c``, ``verts``, ``support``, ``area``, ``fill``
        and ``score``, or None if too few outline points or a degenerate
        enclosing triangle.
    """
    points = hull_outline(hull_mask)
    if len(points) < 10:
        return None
    area, triangle = cv2.minEnclosingTriangle(points)
    if triangle is None or area <= 1e-6:
        return None
    hull_area = int(np.count_nonzero(hull_mask))
    vertices = triangle.reshape(-1, 2).astype(np.float64)
    centre = vertices.mean(0)

    base_area = float(render_triangle(vertices).sum())
    best = None
    best_refine = -np.inf
    # 0.95..1.08 in 1% steps; the +0.001 stop makes np.arange include 1.08.
    for scale in np.arange(0.95, 1.081, 0.01):
        scaled = centre + (vertices - centre) * scale
        G = render_triangle(scaled)
        support = boundary_support(G, near)
        # Small tie-break in favour of the unscaled triangle.
        refine = support - 0.015 * abs(scale - 1.0)
        if refine > best_refine:
            best_refine = refine
            best = {"type": "triangle", "c": tuple(centre), "verts": scaled,
                    "support": support, "area": float(G.sum())}
    best["fill"] = float(hull_area) / max(best["area"], 1.0)
    best["score"] = decision_score({"area": base_area}, hull_area, best["support"])
    return best


@dataclass
class Location:
    """A sign candidate detected in one colour channel.

    Attributes:
        colour: "red" or "blue".
        cmask: Thresholded border-colour pixels.
        hull: Filled convex hull of ``cmask``.
        shape: "circle" or "triangle".
        model: Geometry dict (centre, radius/vertices).
        support: Boundary colour support of the chosen shape, in [0, 1].
        fill: Hull area divided by shape area.
        rank: Overall score used to choose between red and blue candidates.
    """

    colour: str
    cmask: np.ndarray
    hull: np.ndarray
    shape: str
    model: dict
    support: float
    fill: float
    rank: float


def _evaluate_colour(bgr, colour):
    """Detect and score one sign candidate of the given colour.

    Builds the colour mask and its hull, fits a circle and a triangle, keeps
    the better one, then rejects candidates with implausible hull size or a
    centroid too far from the crop centre. The final rank blends the shape
    score with priors for sign-like size and central placement.

    Args:
        bgr: S x S BGR image.
        colour: "red" or "blue".

    Returns:
        Location for the best surviving candidate, or None if no candidate
        passes the gates.
    """
    mask = reference_colour_mask(bgr, colour)
    hull = hull_of(mask)
    hull_area = int(hull.sum())
    if hull_area < MIN_HULL_AREA * S * S or hull_area > MAX_HULL_AREA * S * S:
        return None
    # 5x5 dilation tolerates a few pixels between the ideal outline and the
    # painted border when scoring colour support.
    near = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0

    candidates = [fit for fit in (_best_circle(hull, near), _best_triangle(hull, near))
                  if fit is not None]
    if not candidates:
        return None

    # +0.02 for circles only breaks near-ties; it cannot flip a clear winner.
    best = max(candidates, key=lambda fit: fit["score"]
               + (CIRCLE_BIAS if fit["type"] == "circle" else 0.0))

    ys, xs = np.nonzero(hull)
    centre_distance = float(np.hypot(xs.mean() - S / 2, ys.mean() - S / 2) / S)
    if centre_distance > MAX_SHAPE_CENTRE_DIST:
        return None

    area_fraction = hull_area / float(S * S)
    # Full prior between 8% and 55% of the image; taper to zero below 8%
    # and above 55% (reaching zero at 85%).
    if 0.08 <= area_fraction <= 0.55:
        area_prior = 1.0
    elif area_fraction < 0.08:
        area_prior = float(max(0.0, area_fraction / 0.08))
    else:
        area_prior = float(max(0.0, 1.0 - (area_fraction - 0.55) / 0.30))
    # Centre prior fades linearly and hits zero at half the image width.
    centre_prior = float(max(0.0, 1.0 - centre_distance / 0.50))
    # Rank: 70% shape fit, 20% sign-like size, 10% central placement.
    rank = 0.70 * best["score"] + 0.20 * area_prior + 0.10 * centre_prior

    return Location(
        colour=colour, cmask=mask, hull=hull, shape=best["type"],
        model={k: best[k] for k in ("type", "c", "r", "verts") if k in best},
        support=float(best["support"]), fill=float(best["fill"]), rank=float(rank),
    )


def locate(bgr):
    """Find the best central sign candidate across both colour channels.

    Args:
        bgr: Input image in BGR order, any size; resized to S x S internally.

    Returns:
        The highest-ranked Location, or None when neither red nor blue
        produces a candidate that passes the detection gates.
    """
    img = as_bgr128(bgr)
    evaluations = [_evaluate_colour(img, colour) for colour in ("red", "blue")]
    evaluations = [location for location in evaluations if location is not None]
    if not evaluations:
        return None
    return max(evaluations, key=lambda location: location.rank)


def analyze(bgr):
    """Segment a sign using the raw convex hull, without ideal geometry.

    Args:
        bgr: Input image in BGR order, any size.

    Returns:
        SegResult whose ``G`` is the cleaned hull when colour support is at
        least ``MIN_BOUNDARY_SUPPORT``; otherwise a centred fallback result.
    """
    img = as_bgr128(bgr)
    location = locate(img)
    if location is None or location.support < MIN_BOUNDARY_SUPPORT:
        return fallback_result(img)

    confidence = confidence_from_support_fill(location.support, location.fill)
    model = dict(location.model, colour=location.colour)
    return finish_result(img, location.colour, location.hull, location.cmask,
                         location.shape, model, confidence)
