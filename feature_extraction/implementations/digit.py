"""Structural features for canonical left digits and inner pictograms."""

import cv2
import numpy as np
from skimage.morphology import skeletonize

from feature_extraction.config import DigitConfig


def _to_binary(image: np.ndarray) -> np.ndarray:
    """Return a contiguous uint8 binary image where non-zero pixels are ink."""
    arr = np.asarray(image)
    if arr.size == 0:
        return np.zeros(arr.shape[:2], dtype=np.uint8)

    if arr.ndim == 3:
        if arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
        elif arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
        else:
            arr = arr[..., 0]
    elif arr.ndim == 1:
        arr = arr.reshape(1, -1)
    elif arr.ndim > 3:
        arr = np.squeeze(arr)
        if arr.ndim != 2:
            arr = arr.reshape(arr.shape[-2], arr.shape[-1])

    return (arr > 0).astype(np.uint8)


def _zoning(binary: np.ndarray, grid: int) -> np.ndarray:
    """Per-cell ink fractions for a ``grid x grid`` partition."""
    grid = int(grid)
    if grid <= 0:
        return np.zeros((0,), dtype=np.float32)

    values: list[float] = []
    for row in np.array_split(binary, grid, axis=0):
        for cell in np.array_split(row, grid, axis=1):
            values.append(float(cell.mean()) if cell.size else 0.0)
    return np.asarray(values, dtype=np.float32)


def _profile(profile: np.ndarray, bins: int) -> np.ndarray:
    """Resample a 1D projection to ``bins`` by summing each band."""
    bins = int(bins)
    if bins <= 0:
        return np.zeros((0,), dtype=np.float32)

    profile = np.asarray(profile, dtype=np.float64).reshape(-1)
    if profile.size == 0:
        return np.zeros((bins,), dtype=np.float32)

    return np.asarray(
        [chunk.sum() for chunk in np.array_split(profile, bins)],
        dtype=np.float32,
    )


def _count_transitions(line: np.ndarray) -> float:
    """Count 0 -> 1 transitions along a single scan line."""
    line = np.asarray(line, dtype=np.uint8).reshape(-1)
    if line.size < 2:
        return 0.0
    return float(np.count_nonzero((line[:-1] == 0) & (line[1:] == 1)))


def _crossings(binary: np.ndarray, lines: int) -> np.ndarray:
    """Stroke crossing counts along evenly spaced rows and columns."""
    lines = int(lines)
    if lines <= 0:
        return np.zeros((0,), dtype=np.float32)

    h, w = binary.shape
    if h == 0 or w == 0:
        return np.zeros((2 * lines,), dtype=np.float32)

    row_indices = np.linspace(0, h - 1, lines).round().astype(int)
    col_indices = np.linspace(0, w - 1, lines).round().astype(int)

    horizontal = np.asarray(
        [_count_transitions(binary[row, :]) for row in row_indices],
        dtype=np.float32,
    )
    vertical = np.asarray(
        [_count_transitions(binary[:, col]) for col in col_indices],
        dtype=np.float32,
    )

    horizontal /= float(max(w, 1))
    vertical /= float(max(h, 1))
    return np.concatenate([horizontal, vertical]).astype(np.float32)


def _euler_number(binary: np.ndarray) -> float:
    """Euler number: connected components minus enclosed holes."""
    if binary.size == 0:
        return 0.0

    foreground_count, _ = cv2.connectedComponents(binary, connectivity=8)
    foreground = max(int(foreground_count) - 1, 0)

    inverse = (binary == 0).astype(np.uint8)
    background_count, background_labels = cv2.connectedComponents(
        inverse, connectivity=8
    )
    border = np.concatenate(
        (
            background_labels[0, :],
            background_labels[-1, :],
            background_labels[:, 0],
            background_labels[:, -1],
        )
    )
    border_labels = np.unique(border)
    border_labels = border_labels[border_labels != 0]
    holes = max((int(background_count) - 1) - int(border_labels.size), 0)
    return float(foreground - holes)


def _component_count(binary: np.ndarray) -> float:
    """Number of foreground connected components."""
    if binary.size == 0:
        return 0.0
    count, _ = cv2.connectedComponents(binary, connectivity=8)
    return float(max(int(count) - 1, 0))


def _shape_scalars(binary: np.ndarray) -> np.ndarray:
    """Aspect ratio, solidity, Euler number, and normalized centroid."""
    h, w = binary.shape
    ys, xs = np.nonzero(binary)
    ink_area = float(xs.size)
    if ink_area == 0.0:
        return np.zeros((5,), dtype=np.float32)

    bbox_w = int(xs.max()) - int(xs.min()) + 1
    bbox_h = int(ys.max()) - int(ys.min()) + 1
    aspect = float(bbox_w) / float(max(bbox_h, 1))

    points = np.column_stack((xs, ys)).astype(np.int32)
    hull = cv2.convexHull(points)
    hull_area = (
        float(cv2.contourArea(hull))
        if hull is not None and len(hull) >= 3
        else 0.0
    )
    solidity = ink_area / max(hull_area, 1.0)

    euler = _euler_number(binary)
    cx = float(xs.mean()) / float(max(w - 1, 1))
    cy = float(ys.mean()) / float(max(h - 1, 1))

    return np.asarray([aspect, solidity, euler, cx, cy], dtype=np.float32)


def _mask_features(mask: np.ndarray, cfg: DigitConfig) -> np.ndarray:
    """Coarse structural features from the canonical inner binary mask."""
    binary = _to_binary(mask)
    zoning = _zoning(binary, cfg.inner_zoning_grid)
    total_ink_fraction = float(binary.mean()) if binary.size else 0.0
    components = _component_count(binary)
    return np.concatenate(
        [zoning, np.asarray([total_ink_fraction, components], dtype=np.float32)]
    )


def _skeleton_features(binary: np.ndarray) -> np.ndarray:
    """Skeleton topology: endpoint/junction counts, normalized length, 2 leftmost endpoints."""
    h, w = binary.shape
    ink_area = float(binary.sum())
    if ink_area == 0.0 or h == 0 or w == 0:
        return np.zeros((7,), dtype=np.float32)

    skel = skeletonize(binary > 0).astype(np.uint8)
    skel_len = float(skel.sum())
    if skel_len == 0.0:
        return np.zeros((7,), dtype=np.float32)

    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbors = cv2.filter2D(skel, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT)
    on_skel = skel > 0
    endpoint_mask = on_skel & (neighbors == 1)

    endpoint_count = float(np.count_nonzero(endpoint_mask))
    junction_count = float(np.count_nonzero(on_skel & (neighbors >= 3)))
    norm_length = skel_len / float(np.sqrt(max(ink_area, 1.0)))

    ey, ex = np.nonzero(endpoint_mask)
    coords = [0.0, 0.0, 0.0, 0.0]
    if ex.size > 0:
        order = np.lexsort((ey, ex))
        dx = float(max(w - 1, 1))
        dy = float(max(h - 1, 1))
        for i, idx in enumerate(order[:2]):
            coords[2 * i] = float(ex[idx]) / dx
            coords[2 * i + 1] = float(ey[idx]) / dy

    return np.asarray(
        [endpoint_count, junction_count, norm_length, *coords],
        dtype=np.float32,
    )


def digit_features(
    crop: np.ndarray,
    cfg: DigitConfig,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute structural features for a canonical left digit.

    Args:
        crop: uint8 (H, W) binary left-digit crop. A 3-channel image is also
              accepted and converted to grayscale before binarization.
        cfg: Digit feature configuration.
        mask: optional uint8 (H, W) binary inner-pictogram mask, typically
              ``canonical.inner_binary``. When provided, coarse zoning, total
              ink fraction, and connected-component count are appended.
    Returns:
        1D float32 vector of digit and inner-pictogram structural features.
    """
    binary = _to_binary(crop)
    h, w = binary.shape

    total_ink = float(binary.sum())
    row_sums = binary.sum(axis=1) if h else np.zeros((0,), dtype=np.uint8)
    col_sums = binary.sum(axis=0) if w else np.zeros((0,), dtype=np.uint8)
    norm = total_ink + 1e-6

    parts: list[np.ndarray] = [
        _zoning(binary, grid) for grid in cfg.zoning_grids
    ]
    parts.extend(
        [
            _profile(row_sums, cfg.profile_bins) / norm,
            _profile(col_sums, cfg.profile_bins) / norm,
            _crossings(binary, cfg.crossing_lines),
            _shape_scalars(binary),
        ]
    )
    if mask is not None:
        parts.append(_mask_features(mask, cfg))
    if cfg.use_skeleton:
        parts.append(_skeleton_features(binary))

    features = np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32)
    return np.nan_to_num(
        features.astype(np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )
