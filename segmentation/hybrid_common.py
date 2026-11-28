"""Shared result type and geometry helpers for the hybrid stages."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import CircleModel

try:
    from traffic_sign.common import IMG_SIZE
except ImportError:                     # allow use outside the repo
    IMG_SIZE = 128

S = IMG_SIZE
N_SECTORS = 24                # angular resolution of the boundary-validity map
# Border ring width as a fraction of the equal-area radius: triangles need a
# thinner ring because their corners leave less room inside the shape.
RING_FRAC = {"circle": 0.20, "triangle": 0.12}


@dataclass
class SegResult:
    """Result shared by all segmentation stages.

    Attributes:
        shape: "circle", "triangle" or "fallback".
        color: Detected border colour, or "unknown".
        G: Full sign mask (S x S, 0/1).
        inner: Sign interior after removing the border ring (0/1).
        V: Per-pixel validity in [0, 1], derived from colour support around
            the boundary; used to down-weight unreliable pictogram pixels.
        gray_norm: Normalised grayscale image masked by ``G``.
        ring_vis: One colour-support score per angular sector.
        model: Fitted geometry (centre, radius/vertices) plus stage extras.
        confidence: Stage-specific score in [0, 1].
        img: Resized S x S BGR input.
        cmask: Border-colour pixels inside ``G`` (0/1).
    """
    shape: str          # "circle" | "triangle" | "fallback"
    color: str          # "red" | "blue" | "unknown"
    G: np.ndarray       # full sign mask (0/1)
    inner: np.ndarray   # pictogram region (ring removed, 0/1)
    V: np.ndarray       # per-pixel validity in [0, 1]
    gray_norm: np.ndarray
    ring_vis: np.ndarray
    model: dict
    confidence: float
    img: np.ndarray     # resized input (S x S x 3)
    cmask: np.ndarray   # border-colour pixels inside G (0/1)


def as_bgr128(bgr):
    """Return the image at S x S without copying an already-sized input.

    Args:
        bgr: BGR image of any size.

    Returns:
        The same array if it is already S x S, otherwise a resized copy.
    """
    if bgr.shape[:2] == (S, S):
        return bgr
    return cv2.resize(bgr, (S, S), interpolation=cv2.INTER_AREA)


def kasa_circle(points):
    """Fit a least-squares circle to 2-D points.

    Args:
        points: Array of ``(x, y)`` points, normally the hull outline.

    Returns:
        Tuple ``(cx, cy, r)``. ``r`` is floored at 1e-6 so a degenerate point
        set cannot yield a zero-radius circle downstream.
    """
    model = CircleModel.from_estimate(np.asarray(points, dtype=np.float64))
    (cx, cy), radius = model.center, model.radius
    return float(cx), float(cy), float(max(radius, 1e-6))


def render_circle(cx, cy, radius):
    """Rasterise a filled circle into an S x S binary mask.

    The centre and radius are rounded to whole pixels, so small scale
    changes can produce an identical mask.

    Args:
        cx, cy: Sub-pixel centre coordinates.
        radius: Radius in pixels, clamped to at least 1 so cv2 can draw it.

    Returns:
        uint8 mask of shape (S, S), 1 inside the circle.
    """
    G = np.zeros((S, S), np.uint8)
    cv2.circle(G, (int(round(cx)), int(round(cy))), max(1, int(round(radius))), 1, -1)
    return G


def render_triangle(vertices):
    """Rasterise a filled convex polygon (normally three vertices).

    Args:
        vertices: Array of ``(x, y)`` vertices, rounded to integer pixels.

    Returns:
        uint8 mask of shape (S, S), 1 inside the polygon.
    """
    G = np.zeros((S, S), np.uint8)
    cv2.fillConvexPoly(G, np.round(vertices).astype(np.int32), 1)
    return G


def boundary_band(mask, width=1):
    """Extract the outer band of a binary mask.

    Args:
        mask: Binary mask (any positive value counts as foreground).
        width: Band thickness in pixels; the default 1 gives the outline.

    Returns:
        uint8 mask containing only foreground pixels no more than ``width``
        pixels from the background.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                       (2 * width + 1, 2 * width + 1))
    return mask & ~cv2.erode(mask, kernel)


def boundary_support(shape_mask, near_mask):
    """Measure how much of a shape's outline lies on sign colour.

    Args:
        shape_mask: Candidate geometric mask.
        near_mask: Colour mask, usually dilated to tolerate small offsets.

    Returns:
        Mean of ``near_mask`` over the shape's 1-pixel boundary band, in
        [0, 1]. Returns 0.0 when the mask has no boundary pixels.
    """
    band = boundary_band(shape_mask, 1) > 0
    if not band.any():
        return 0.0
    return float(near_mask[band].mean())


def _sector_validity(G, near, centre):
    """Score colour support per angular wedge around ``centre``.

    Boundary pixels are bucketed into ``N_SECTORS`` wedges of 360/N_SECTORS
    degrees (15 degrees each). Each wedge's fraction of colour-supported
    boundary pixels is then broadcast over the pixels of ``G`` in that wedge.

    Args:
        G: Binary shape mask.
        near: Dilated colour mask.
        centre: ``(x, y)`` point defining the wedge origins.

    Returns:
        Tuple ``(V, sector_support)``: V is an S x S float validity map
        inside G; sector_support holds one score per wedge.
    """
    band = boundary_band(G, 1) > 0
    ys, xs = np.nonzero(band)
    sector_support = np.zeros(N_SECTORS, np.float32)
    if len(xs) == 0:
        return np.zeros((S, S), np.float32), sector_support

    cx, cy = centre
    angles = (np.degrees(np.arctan2(ys - cy, xs - cx)) + 360.0) % 360.0
    sectors = (angles / (360.0 / N_SECTORS)).astype(int) % N_SECTORS
    hits = np.bincount(sectors, weights=near[ys, xs].astype(np.float32), minlength=N_SECTORS)
    counts = np.bincount(sectors, minlength=N_SECTORS).astype(np.float32)
    sector_support = np.divide(hits, counts, out=np.zeros(N_SECTORS, np.float32),
                               where=counts > 0)

    grid_y, grid_x = np.mgrid[0:S, 0:S]
    pixel_angles = (np.degrees(np.arctan2(grid_y - cy, grid_x - cx)) + 360.0) % 360.0
    pixel_sectors = (pixel_angles / (360.0 / N_SECTORS)).astype(int) % N_SECTORS
    V = (sector_support[pixel_sectors] * (G > 0)).astype(np.float32)
    return V, sector_support


def plausible_geometry(area_fraction, centre_distance, *, min_area, max_area,
                       max_centre_dist):
    """Check that a candidate is sign-sized and near the image centre.

    Args:
        area_fraction: Candidate area as a fraction of S*S.
        centre_distance: Distance from the image centre, in the same units as
            ``max_centre_dist`` (pixels at both call sites).
        min_area, max_area: Strict accepted bounds on ``area_fraction``.
        max_centre_dist: Largest accepted centre distance.

    Returns:
        True when both checks pass.
    """
    return (min_area < area_fraction < max_area
            and centre_distance <= max_centre_dist)


def confidence_from_support_fill(support, fill):
    """Combine boundary support and hull fill into a stage confidence.

    Border support contributes 60%; hull fill adds up to 40% more, capped at
    a fill of 1.0. This expression is shared by the hull and fit stages.
    """
    return support * (0.6 + 0.4 * min(fill, 1.0))


def finish_result(img, colour, G, cmask, shape, model, confidence, *,
                  uniform_validity=False):
    """Assemble the SegResult returned by every segmentation stage.

    Removes a border ring from ``G`` to form ``inner``, computes per-sector
    boundary validity, and masks the normalised grayscale image by ``G``.

    Args:
        img: S x S BGR image.
        colour: Detected colour name, or "unknown".
        G: Full sign mask.
        cmask: Raw border-colour pixels.
        shape: "circle", "triangle" or "fallback".
        model: Geometry dict (centre, radius/vertices and extras).
        confidence: Final confidence score.
        uniform_validity: When True, skip the per-sector analysis and use a
            flat validity map (``V = G``, ``ring_vis`` all ones), as the
            primary stage does.

    Returns:
        SegResult with derived fields populated; ``cmask`` is clipped to ``G``.
    """
    G = (np.asarray(G) > 0).astype(np.uint8)
    # Equal-area radius lets the ring scale with sign size; the 1-pixel floor
    # avoids sqrt(0) on an empty mask.
    r_eq = np.sqrt(max(int(G.sum()), 1) / np.pi)
    ring_width = RING_FRAC["triangle" if shape == "triangle" else "circle"] * r_eq
    inner = (ndi.distance_transform_edt(G) > ring_width).astype(np.uint8)

    if uniform_validity:
        # Primary stage: no per-sector colour evidence is available.
        V = (G > 0).astype(np.float32)
        ring_vis = np.ones(N_SECTORS, np.float32)
    else:
        # 5x5 dilation lets the colour mask tolerate small outline misalignment.
        near = cv2.dilate((cmask > 0).astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0
        centre = model.get("c", (S / 2, S / 2))
        V, ring_vis = _sector_validity(G, near, centre)
        V = np.clip(V * (G > 0), 0, 1).astype(np.float32)

    # /255 maps 8-bit grayscale into [0, 1].
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    return SegResult(
        shape=shape, color=colour, G=G, inner=inner, V=V,
        gray_norm=gray * G, ring_vis=ring_vis,
        model=dict(model), confidence=float(confidence), img=img,
        cmask=((cmask > 0) & (G > 0)).astype(np.uint8),
    )


def fallback_result(img, *, colour="unknown", cmask=None, model=None,
                    uniform_validity=False):
    """Return a neutral centred disk when no sign-like shape is found.

    Args:
        img: S x S BGR image.
        colour: Reported colour; defaults to "unknown".
        cmask: Colour mask to keep inside the disk; defaults to empty.
        model: Geometry dict to report; defaults to the disk itself.
        uniform_validity: Forwarded to :func:`finish_result`.

    Returns:
        SegResult with shape="fallback", confidence=0.0 and a disk covering
        45% of the image radius, roughly a typical sign size.
    """
    G = render_circle(S / 2, S / 2, 0.45 * S)
    if model is None:
        model = {"type": "circle", "c": (S / 2, S / 2), "r": 0.45 * S}
    if cmask is None:
        cmask = np.zeros((S, S), np.uint8)
    return finish_result(img, colour, G, cmask, "fallback", model, 0.0,
                         uniform_validity=uniform_validity)
