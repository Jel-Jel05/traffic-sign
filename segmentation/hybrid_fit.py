"""Secondary stage: snap an ideal circle or triangle onto the detected hull.

:func:`analyze` refines the geometry proposed by :mod:`hybrid_hull` so the
outline follows the painted border. When that ideal shape is weak, it
degrades to the raw hull rather than returning a confidently wrong shape.
"""
from __future__ import annotations

import cv2
import numpy as np

from hybrid_common import (S, as_bgr128, boundary_support,
                           confidence_from_support_fill, finish_result,
                           kasa_circle, plausible_geometry, render_circle,
                           render_triangle)
from hybrid_hull import analyze as hull_analyze
from hybrid_hull import hull_outline, locate

# A refined shape is accepted only if it is well supported, sign-sized and central.
MIN_FIT_SUPPORT = 0.18      # >=18% of the ideal outline on dilated border colour
MIN_FIT_AREA = 0.03         # >=3% of the 128x128 image: reject specks
MAX_FIT_AREA = 0.90         # <=90%: reject shapes covering almost the whole crop
MAX_FIT_CENTRE_DIST = 0.31  # centroid <=31% of S from the image centre


def _refine(render, support_of, scales):
    """Pick the scale whose rendered shape best matches the sign colour.

    For every scale the candidate mask is ``render(scale)`` and its raw score
    is ``support_of(mask)``. The score used for ranking subtracts a small
    ``0.015 * abs(scale - 1)`` penalty (at most 0.0015 for a 10% rescale), so
    ties are resolved in favour of the original geometry fit.

    Args:
        render: Callable mapping a scale factor to an S x S uint8 mask.
        support_of: Callable scoring a mask against the dilated colour support.
        scales: Iterable of candidate scale factors.

    Returns:
        Tuple ``(scale, mask, support)`` for the best candidate, where
        ``support`` is the unpenalised score. Returns None for empty ``scales``.
    """
    best = None
    best_score = -np.inf
    for scale in scales:
        G = render(scale)
        support = support_of(G)
        # Penalise large rescales so the fit stays close to the raw shape.
        score = support - 0.015 * abs(scale - 1.0)
        if score > best_score:
            best_score = score
            best = (scale, G, support)
    return best


def analyze(bgr):
    """Segment a sign by fitting ideal geometry to its colour support.

    Locates the central red/blue hull, fits a circle or triangle through its
    outline, then searches nearby scales for the version whose rasterised
    boundary sits best on the dilated colour mask. If no sign is detected,
    or the refined shape fails the support/area/centre checks, the result
    falls back to the raw hull stage.

    Args:
        bgr: Input image in BGR order, any size; resized to S x S internally.

    Returns:
        SegResult with ``G`` set to the ideal circle/triangle mask and a
        confidence combining boundary support and hull fill.
    """
    img = as_bgr128(bgr)
    location = locate(img)
    if location is None:
        return hull_analyze(img)

    hull = location.hull
    hull_area = float(np.count_nonzero(hull))
    # 5x5 dilation tolerates a few pixels of error between the ideal outline
    # and the painted border when measuring colour support.
    near = cv2.dilate((location.cmask > 0).astype(np.uint8),
                      cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
    points = hull_outline(hull)

    if location.shape == "circle":
        cx, cy, r = kasa_circle(points)
        (_, _), r_min = cv2.minEnclosingCircle(points)
        # Least squares is noisy; keep r within 85%-120% of the enclosing radius.
        r = float(np.clip(r, 0.85 * r_min, 1.20 * r_min))
        scale, G, support = _refine(
            lambda s: render_circle(cx, cy, max(1.0, r * s)),
            lambda mask: boundary_support(mask, near),
            # 0.94..1.10 in 1% steps; the +0.001 stop makes np.arange include 1.10.
            np.arange(0.94, 1.101, 0.01),
        )
        model = {"type": "circle", "c": (float(cx), float(cy)), "r": float(r * scale)}
    else:
        _, triangle = cv2.minEnclosingTriangle(points.reshape(-1, 1, 2))
        vertices = triangle.reshape(-1, 2).astype(np.float64)
        centre = vertices.mean(0)
        scale, G, support = _refine(
            lambda s: render_triangle(centre + (vertices - centre) * s),
            lambda mask: boundary_support(mask, near),
            # 0.92..1.08 in 1% steps: triangles are less stable, so allow a wider search.
            np.arange(0.92, 1.081, 0.01),
        )
        model = {"type": "triangle", "c": tuple(float(v) for v in centre),
                 "verts": centre + (vertices - centre) * scale}

    area_fraction = float(G.sum()) / (S * S)
    ys, xs = np.nonzero(G)
    centre_distance = (float(np.hypot(xs.mean() - S / 2, ys.mean() - S / 2) / S)
                       if len(xs) else 1.0)
    # Capped at 1.5; confidence below clamps it again at 1.0.
    fill = float(np.clip(hull_area / max(int(G.sum()), 1), 0.0, 1.5))

    if (support < MIN_FIT_SUPPORT
            or not plausible_geometry(area_fraction, centre_distance,
                                      min_area=MIN_FIT_AREA, max_area=MAX_FIT_AREA,
                                      max_centre_dist=MAX_FIT_CENTRE_DIST)):
        # Weak or off-centre fits fall back to the raw hull.
        return hull_analyze(img)

    confidence = confidence_from_support_fill(support, fill)
    return finish_result(img, location.colour, G, location.cmask, location.shape,
                         model, confidence)
