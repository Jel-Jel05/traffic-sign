"""Execution engine for the Traffic Sign Processing Laboratory.

This module deliberately wraps the project's real implementations:

    traffic_sign.preprocessing.preprocess.preprocess
    traffic_sign.preprocessing.preprocess_pipeline.preprocess_pipeline
    traffic_sign.segmentation.segment.*
    traffic_sign.feature_extraction.feature_set.FeatureSet
    traffic_sign.feature_extraction.implementations.histogram.hist_features
    traffic_sign.feature_extraction.implementations.hog.hog_features_with_visualization

No image-processing algorithm is reimplemented here.  The only code in this
file is orchestration (input resolution, compatibility checks, artifact
serialisation and bookkeeping).
"""

from __future__ import annotations

import csv
import datetime as _dt
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
TRAFFIC_ROOT = LAB_DIR.parent
REPO_PARENT = TRAFFIC_ROOT.parent
if str(REPO_PARENT) not in sys.path:
    sys.path.insert(0, str(REPO_PARENT))

from traffic_sign.common import IMG_SIZE  # noqa: E402
from traffic_sign.preprocessing.preprocess import preprocess  # noqa: E402
from traffic_sign.preprocessing.preprocess_pipeline import preprocess_pipeline  # noqa: E402
from traffic_sign.segmentation import segment as segment_module  # noqa: E402
from traffic_sign.segmentation.segment import (  # noqa: E402
    COLOR_FLOOR,
    MIN_COLOR_AREA,
    N_SECTORS,
    RING_FRAC,
    S as SEG_S,
    binarize,
    boundary_points,
    color_maps,
    debug_overlay,
    fit_circle,
    fit_triangle,
    local_norm,
    render_G,
    ring_validity,
)
from traffic_sign.feature_extraction.config import (  # noqa: E402
    CROP_SIZE,
    FeatureConfig,
    HistConfig,
    HoGConfig,
)
from traffic_sign.feature_extraction.feature_set import FeatureSet  # noqa: E402
from traffic_sign.feature_extraction.implementations.histogram import hist_features  # noqa: E402
from traffic_sign.feature_extraction.implementations.hog import (  # noqa: E402
    hog_features_with_visualization,
)

OUTPUTS_DIR = LAB_DIR / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_STAGES = 60
EXPERIMENT_RE = re.compile(r"^[A-Za-z0-9._-]+$")
STAGE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------
class LabError(Exception):
    """An error that should be shown to the user with a helpful explanation."""

    def __init__(
        self,
        message: str,
        *,
        details: str | None = None,
        suggestion: str | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details = details
        self.suggestion = suggestion


class InputCompatibilityError(LabError):
    pass


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return value


def _url(exp_id: str, filename: str) -> str:
    return f"/outputs/{exp_id}/{filename}"


def _write_png(path: Path, image: np.ndarray) -> None:
    image = np.ascontiguousarray(image)
    if not cv2.imwrite(str(path), image):
        raise LabError(f"Could not write image file {path.name}.")


def _save_bgr(
    outdir: Path,
    exp_id: str,
    name: str,
    image: np.ndarray,
    images: list[dict[str, Any]],
    label: str,
    *,
    key: str | None = None,
    kind: str = "image",
) -> str:
    _write_png(outdir / f"{name}.png", image)
    url = _url(exp_id, f"{name}.png")
    entry: dict[str, Any] = {"key": key, "label": label, "url": url, "kind": kind}
    images.append(entry)
    return url


def _mask_to_u8(mask: np.ndarray) -> np.ndarray:
    arr = np.asarray(mask)
    if arr.dtype == np.bool_:
        return (arr.astype(np.uint8) * 255)
    if arr.dtype == np.uint8:
        if arr.size and int(arr.max()) <= 1:
            return arr * 255
        return arr
    arr = np.clip(arr.astype(np.float32), 0.0, 1.0)
    return (arr * 255).astype(np.uint8)


def _save_mask(
    outdir: Path,
    exp_id: str,
    name: str,
    mask: np.ndarray,
    images: list[dict[str, Any]],
    label: str,
    *,
    key: str | None = None,
) -> str:
    return _save_bgr(
        outdir, exp_id, name, _mask_to_u8(mask), images, label, key=key, kind="mask"
    )


def _float_to_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    return (np.clip(a, 0.0, 1.0) * 255).astype(np.uint8)


def _save_float_map(
    outdir: Path,
    exp_id: str,
    name: str,
    arr: np.ndarray,
    images: list[dict[str, Any]],
    label: str,
    *,
    key: str | None = None,
) -> str:
    return _save_bgr(
        outdir,
        exp_id,
        name,
        _float_to_u8(arr),
        images,
        label,
        key=key,
        kind="map",
    )


def _save_colormap(
    outdir: Path,
    exp_id: str,
    name: str,
    cmap: np.ndarray,
    images: list[dict[str, Any]],
    label: str,
    *,
    channel: int,
    key: str | None = None,
) -> str:
    canvas = np.zeros((*cmap.shape[:2], 3), np.uint8)
    canvas[..., channel] = _float_to_u8(cmap)
    return _save_bgr(
        outdir, exp_id, name, canvas, images, label, key=key, kind="map"
    )


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(_jsonable(obj), indent=2), encoding="utf-8")


def _write_vector_csv(path: Path, vector: np.ndarray) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["index", "value"])
        for index, value in enumerate(vector):
            writer.writerow([index, float(value)])


def _stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64).ravel()
    if arr.size == 0:
        return {"min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "l2": 0.0}
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "l2": float(np.sqrt(np.sum(arr * arr))),
    }


def _now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds")


def _new_experiment_id() -> str:
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


def is_valid_experiment_id(exp_id: str) -> bool:
    return bool(EXPERIMENT_RE.match(exp_id)) and exp_id not in {".", ".."} and not exp_id.startswith(".")


# ---------------------------------------------------------------------------
# Parameter schemas
# ---------------------------------------------------------------------------
def _param(
    key: str,
    label: str,
    kind: str,
    default: Any,
    **extra: Any,
) -> dict[str, Any]:
    data = {"key": key, "label": label, "type": kind, "default": default}
    data.update(extra)
    return data


SIZE_PARAM = _param(
    "size",
    "Output size (px)",
    "int",
    IMG_SIZE,
    min=16,
    max=512,
    step=1,
    help="Forwarded to preprocess(size=...). The output is always square.",
)

HIST_PARAMS = [
    _param(
        "color_space",
        "Color space",
        "select",
        "rgb",
        choices=["rgb", "hsv", "lab"],
        help="HistConfig.color_space",
    ),
    _param(
        "bins",
        "Bins (3 channels)",
        "int_tuple",
        [16, 16, 16],
        length=3,
        min=2,
        max=256,
        help="HistConfig.bins",
    ),
    _param(
        "norm",
        "Normalisation",
        "select",
        "none",
        choices=["none", "l1", "l2"],
        help="HistConfig.norm",
    ),
]

HOG_PARAMS = [
    _param(
        "orientations",
        "Orientations",
        "int",
        9,
        min=1,
        max=36,
        step=1,
        help="HoGConfig.orientations",
    ),
    _param(
        "pixels_per_cell",
        "Pixels per cell",
        "int_tuple",
        [8, 8],
        length=2,
        min=1,
        max=128,
        help="HoGConfig.pixels_per_cell",
    ),
    _param(
        "cells_per_block",
        "Cells per block",
        "int_tuple",
        [2, 2],
        length=2,
        min=1,
        max=16,
        help="HoGConfig.cells_per_block",
    ),
]


# ---------------------------------------------------------------------------
# Catalog (only operations that actually exist)
# ---------------------------------------------------------------------------
PREPROCESSING_OPS = [
    {
        "method": "none",
        "name": "Resize only",
        "description": "Resize to the configured square size. No image treatment.",
        "treatment": False,
    },
    {
        "method": "clahe",
        "name": "CLAHE",
        "description": (
            "Contrast-limited adaptive histogram equalisation on the LAB L channel. "
            "The implementation uses clipLimit=2.0 and tileGridSize=(4, 4)."
        ),
        "treatment": True,
    },
    {
        "method": "white_balance",
        "name": "White balance",
        "description": (
            "Bounded gray-world channel gain. Gains are clipped to 0.8-1.2 to avoid "
            "over/under exposure."
        ),
        "treatment": True,
    },
    {
        "method": "median",
        "name": "Median blur",
        "description": "3x3 median blur applied after resize.",
        "treatment": True,
    },
    {
        "method": "exposure_gamma",
        "name": "Exposure gamma",
        "description": (
            "Adaptive gamma correction on YCrCb luminance (gamma 0.75 for dark images, "
            "1.25 for bright images, otherwise unchanged)."
        ),
        "treatment": True,
    },
    {
        "method": "local_gain",
        "name": "Local gain",
        "description": (
            "Mild Gaussian illumination-field compensation on luminance. Gains are "
            "clipped to 0.75-1.50; zero-valued pixels stay zero."
        ),
        "treatment": True,
    },
    {
        "method": "bilateral",
        "name": "Bilateral filter",
        "description": "Bilateral filter with d=5, sigmaColor=25, sigmaSpace=2.",
        "treatment": True,
    },
    {
        "method": "salt_pepper",
        "name": "Salt & pepper repair",
        "description": (
            "Repairs only isolated near-black/near-white outliers in smooth "
            "neighbourhoods. Runs at native resolution before resize."
        ),
        "treatment": True,
    },
    {
        "method": "median_native",
        "name": "Median (native resolution)",
        "description": (
            "3x3 median blur applied at native resolution before resize, so one-pixel "
            "impulses are not expanded by interpolation."
        ),
        "treatment": True,
    },
]

PREPROCESSING = [
    {
        "id": f"preprocess:{op['method']}",
        "category": "preprocessing",
        "operation": op["method"],
        "name": f"preprocess(method=\"{op['method']}\")",
        "short_name": op["name"],
        "function": "traffic_sign.preprocessing.preprocess.preprocess",
        "description": op["description"],
        "treatment": op["treatment"],
        "params": [SIZE_PARAM],
        "accepts": [
            {"port": "image", "label": "BGR uint8 image (H x W x 3)"},
        ],
        "produces": "image",
        "provides": ["image"],
    }
    for op in PREPROCESSING_OPS
]

PREPROCESSING.append(
    {
        "id": "preprocess:pipeline",
        "category": "preprocessing",
        "operation": "pipeline",
        "name": 'preprocess_pipeline()',
        "short_name": "Full preprocessing pipeline",
        "function": "traffic_sign.preprocessing.preprocess_pipeline.preprocess_pipeline",
        "description": (
            "Team-recommended full pipeline: white-circle and black-spot removal at "
            "native resolution, resize, LAB-L CLAHE contrast recovery and a bilateral "
            "denoising pass, all in one call."
        ),
        "treatment": True,
        "params": [
            SIZE_PARAM,
            _param(
                "clean_overlays",
                "Remove overlays",
                "bool",
                True,
                help="preprocess_pipeline(clean_overlays=...). Enables white-circle and black-spot removal.",
            ),
        ],
        "accepts": [
            {"port": "image", "label": "BGR uint8 image (H x W x 3)"},
        ],
        "produces": "image",
        "provides": ["image"],
        "note": (
            "This is the team's combined pipeline function, not a single treatment. It "
            "normalises the input to BGR uint8, optionally removes translucent overlays, "
            "resizes, applies CLAHE on the LAB L channel and finally a bilateral filter."
        ),
    }
)


SEGMENTATION = [
    {
        "id": "segment",
        "category": "segmentation",
        "operation": "segment",
        "kind": "complete",
        "name": "segment()",
        "short_name": "Complete segmentation",
        "function": "traffic_sign.segmentation.segment.segment",
        "description": (
            "Complete classical segmentation pipeline. Returns a SegResult containing "
            "G, inner, V, gray_norm, ring_vis, shape, color, confidence, model and img. "
            "This is the operation that produces a complete segmentation result."
        ),
        "params": [],
        "accepts": [
            {"port": "image", "label": "BGR uint8 image"},
        ],
        "produces": "segresult",
        "provides": ["segresult", "image", "model", "mask"],
        "note": (
            "segment() itself takes no arguments. The module constants (S=128, "
            "COLOR_FLOOR=40, MIN_COLOR_AREA=0.01, N_SECTORS=24, ...) are fixed; the lab "
            "does not modify them."
        ),
    },
    {
        "id": "color_maps",
        "category": "segmentation",
        "operation": "color_maps",
        "kind": "diagnostic",
        "name": "color_maps()",
        "short_name": "Redness / blueness maps",
        "function": "traffic_sign.segmentation.segment.color_maps",
        "description": "Illumination-robust red and blue chromaticity maps.",
        "params": [],
        "accepts": [
            {"port": "image", "label": "BGR uint8 image"},
            {"port": "segresult", "label": "SegResult (uses .img)"},
        ],
        "produces": "colormaps",
        "provides": ["colormaps"],
    },
    {
        "id": "binarize",
        "category": "segmentation",
        "operation": "binarize",
        "kind": "diagnostic",
        "name": "binarize()",
        "short_name": "Otsu colour mask",
        "function": "traffic_sign.segmentation.segment.binarize",
        "description": (
            "Otsu threshold with the implementation's colour floor, followed by "
            "morphological closing and small-component removal."
        ),
        "params": [
            _param(
                "map",
                "Colour map",
                "select",
                "red",
                choices=["red", "blue"],
                help="Which output of color_maps() to binarize.",
            )
        ],
        "accepts": [
            {"port": "colormaps", "label": "Colour maps from color_maps()"},
        ],
        "produces": "mask",
        "provides": ["mask"],
        "note": "Requires the two-map artifact produced by color_maps().",
    },
    {
        "id": "boundary_points",
        "category": "segmentation",
        "operation": "boundary_points",
        "kind": "diagnostic",
        "name": "boundary_points()",
        "short_name": "Boundary points",
        "function": "traffic_sign.segmentation.segment.boundary_points",
        "description": "Extract external contour points from a binary mask.",
        "params": [],
        "accepts": [
            {"port": "mask", "label": "Binary mask"},
        ],
        "produces": "points",
        "provides": ["points"],
    },
    {
        "id": "fit_circle",
        "category": "segmentation",
        "operation": "fit_circle",
        "kind": "diagnostic",
        "name": "fit_circle()",
        "short_name": "RANSAC circle fit",
        "function": "traffic_sign.segmentation.segment.fit_circle",
        "description": (
            "Robust circle fit (RANSAC + algebraic refinement) with an angular coverage "
            "score. Returns a model or None when no plausible circle exists."
        ),
        "params": [
            _param(
                "iters",
                "RANSAC iterations",
                "int",
                300,
                min=1,
                max=5000,
                step=1,
                help="fit_circle(iters=...)",
            ),
            _param(
                "tol",
                "Inlier tolerance (px)",
                "float",
                2.0,
                min=0.1,
                max=20.0,
                step=0.1,
                help="fit_circle(tol=...)",
            ),
        ],
        "accepts": [
            {"port": "points", "label": "Boundary points"},
            {"port": "segresult", "label": "SegResult (re-derives points)"},
        ],
        "produces": "model",
        "provides": ["model"],
    },
    {
        "id": "fit_triangle",
        "category": "segmentation",
        "operation": "fit_triangle",
        "kind": "diagnostic",
        "name": "fit_triangle()",
        "short_name": "RANSAC triangle fit",
        "function": "traffic_sign.segmentation.segment.fit_triangle",
        "description": (
            "Multi-line RANSAC plus plausible-triple search for rounded, non-equilateral "
            "triangular signs. Returns a model or None."
        ),
        "params": [],
        "accepts": [
            {"port": "points", "label": "Boundary points"},
            {"port": "segresult", "label": "SegResult (re-derives points)"},
        ],
        "produces": "model",
        "provides": ["model"],
    },
    {
        "id": "render_G",
        "category": "segmentation",
        "operation": "render_G",
        "kind": "diagnostic",
        "name": "render_G()",
        "short_name": "Render G mask",
        "function": "traffic_sign.segmentation.segment.render_G",
        "description": "Render the filled geometric mask from a fitted circle/triangle model.",
        "params": [],
        "accepts": [
            {"port": "model", "label": "Geometry model"},
            {"port": "segresult", "label": "SegResult.model"},
        ],
        "produces": "mask",
        "provides": ["mask"],
    },
    {
        "id": "ring_validity",
        "category": "segmentation",
        "operation": "ring_validity",
        "kind": "diagnostic",
        "name": "ring_validity()",
        "short_name": "Ring validity",
        "function": "traffic_sign.segmentation.segment.ring_validity",
        "description": (
            "Per-sector ring trust from border colour coverage and luminance, interpolated "
            "into a per-pixel validity map V."
        ),
        "params": [],
        "accepts": [
            {"port": "segresult", "label": "SegResult (uses .img, .G, .inner, .model)"},
        ],
        "produces": "maps",
        "provides": ["maps"],
        "note": (
            "The colour mask is re-derived with color_maps() + binarize(), using the "
            "colour selected by segment()."
        ),
    },
    {
        "id": "local_norm",
        "category": "segmentation",
        "operation": "local_norm",
        "kind": "diagnostic",
        "name": "local_norm()",
        "short_name": "Local contrast normalisation",
        "function": "traffic_sign.segmentation.segment.local_norm",
        "description": (
            "Normalised-convolution local contrast normalisation inside G. The lab uses "
            "the same sigma rule as _finish(): max(r_eq / 3, 3)."
        ),
        "params": [],
        "accepts": [
            {"port": "segresult", "label": "SegResult (uses .img and .G)"},
        ],
        "produces": "maps",
        "provides": ["maps"],
    },
    {
        "id": "debug_overlay",
        "category": "segmentation",
        "operation": "debug_overlay",
        "kind": "diagnostic",
        "name": "debug_overlay()",
        "short_name": "Debug overlay",
        "function": "traffic_sign.segmentation.segment.debug_overlay",
        "description": (
            "BGR visualisation: G contour in green, inner region tinted blue, low-validity "
            "pixels tinted red."
        ),
        "params": [],
        "accepts": [
            {"port": "segresult", "label": "SegResult"},
        ],
        "produces": "image",
        "provides": ["image"],
    },
]

FEATURE_FAMILIES = [
    {
        "id": "hist",
        "name": "Color histogram",
        "function": "traffic_sign.feature_extraction.implementations.histogram.hist_features",
        "description": (
            "Per-channel colour histogram concatenated into one vector. The implementation "
            "supports RGB, HSV and LAB plus optional L1/L2 normalisation."
        ),
        "default_enabled": True,
        "params": HIST_PARAMS,
    },
    {
        "id": "hog",
        "name": "HOG",
        "function": "traffic_sign.feature_extraction.implementations.hog.hog_features",
        "description": (
            "Histogram of Oriented Gradients using scikit-image on the grayscale crop, "
            "with L2-Hys block normalisation. The actual visualisation helper "
            "hog_features_with_visualization() is used for the Feature Explorer."
        ),
        "default_enabled": True,
        "params": HOG_PARAMS,
    },
]

FEATURE_OP = {
    "id": "features",
    "category": "feature",
    "operation": "features",
    "name": "Feature extraction",
    "short_name": "FeatureSet",
    "function": "traffic_sign.feature_extraction.feature_set.FeatureSet.extract_features",
    "description": (
        "Run the project's FeatureSet on the resolved 128x128 BGR crop. Individual "
        "feature families can be enabled, configured and concatenated in order. "
        "When the input is a SegResult, features are computed inside the sign mask "
        "(G) instead of the whole crop."
    ),
    "params": [],
    "accepts": [
        {"port": "image", "label": "BGR uint8 image (must be 128x128)"},
        {"port": "segresult", "label": "SegResult (uses .img as crop and .G as mask)"},
    ],
    "produces": "features",
    "provides": ["features"],
    "families": FEATURE_FAMILIES,
    "supports_masks": True,
}

OP_INDEX = {
    op["id"]: op for op in [*PREPROCESSING, *SEGMENTATION, FEATURE_OP]
}

PORT_LABELS = {
    "image": "BGR image",
    "segresult": "SegResult",
    "colormaps": "colour maps",
    "mask": "binary mask",
    "points": "boundary points",
    "model": "geometry model",
    "maps": "float maps",
    "features": "feature vector",
}


def get_catalog() -> dict[str, Any]:
    return {
        "version": "1.0",
        "image_size": IMG_SIZE,
        "crop_size": list(CROP_SIZE),
        "preprocessing": PREPROCESSING,
        "segmentation": SEGMENTATION,
        "feature": FEATURE_OP,
        "limits": {
            "max_upload_bytes": MAX_UPLOAD_BYTES,
            "allowed_extensions": sorted(ALLOWED_EXTENSIONS),
            "max_stages": MAX_STAGES,
        },
        "implementation": {
            "segment_constants": {
                "S": SEG_S,
                "COLOR_FLOOR": COLOR_FLOOR,
                "MIN_COLOR_AREA": MIN_COLOR_AREA,
                "N_SECTORS": N_SECTORS,
                "RING_FRAC": RING_FRAC,
            },
            "crop_size": list(CROP_SIZE),
            "feature_families": [family["id"] for family in FEATURE_FAMILIES],
        },
        "notes": [
            "preprocess.py documents its treatments as alternatives. The lab allows "
            "experimental stacking by calling the real preprocess() function repeatedly; "
            "each call performs its own resize.",
            "segment() resizes to its internal S=128 and returns a SegResult, not just a "
            "mask. Operations that need an image use the SegResult.img field explicitly.",
            "FeatureSet expects uint8 BGR crops of shape (128, 128, 3). When the input is a "
            "SegResult, the crop is SegResult.img and the mask is SegResult.G; when the "
            "input is an image, no mask is applied.",
        ],
    }


# ---------------------------------------------------------------------------
# Input / parameter validation
# ---------------------------------------------------------------------------
def _as_int(value: Any, name: str, lo: int | None = None, hi: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise LabError(f"{name} must be an integer.", details=f"Received {value!r}.")
    value = int(value)
    if lo is not None and value < lo:
        raise LabError(f"{name} must be >= {lo}.", details=f"Received {value}.")
    if hi is not None and value > hi:
        raise LabError(f"{name} must be <= {hi}.", details=f"Received {value}.")
    return value


def _as_float(value: Any, name: str, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise LabError(f"{name} must be a number.", details=f"Received {value!r}.")
    value = float(value)
    if not math.isfinite(value):
        raise LabError(f"{name} must be finite.")
    if lo is not None and value < lo:
        raise LabError(f"{name} must be >= {lo}.", details=f"Received {value}.")
    if hi is not None and value > hi:
        raise LabError(f"{name} must be <= {hi}.", details=f"Received {value}.")
    return value


def _as_int_tuple(
    value: Any, name: str, length: int, lo: int | None = None, hi: int | None = None
) -> tuple[int, ...]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise LabError(f"{name} must be a list of {length} integers.", details=f"Received {value!r}.")
    if len(value) != length:
        raise LabError(f"{name} must contain exactly {length} integers.", details=f"Received {value!r}.")
    return tuple(_as_int(item, f"{name}[{i}]", lo, hi) for i, item in enumerate(value))


def _validate_params(schema: list[dict[str, Any]], raw: Any) -> dict[str, Any]:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise LabError("Stage parameters must be an object.")
    out: dict[str, Any] = {}
    for spec in schema:
        key = spec["key"]
        value = raw.get(key, spec["default"])
        label = spec["label"]
        kind = spec["type"]
        if kind == "int":
            out[key] = _as_int(value, label, spec.get("min"), spec.get("max"))
        elif kind == "float":
            out[key] = _as_float(value, label, spec.get("min"), spec.get("max"))
        elif kind == "select":
            if value not in spec["choices"]:
                raise LabError(
                    f"{label} must be one of {spec['choices']}.",
                    details=f"Received {value!r}.",
                )
            out[key] = value
        elif kind == "bool":
            if not isinstance(value, bool):
                raise LabError(
                    f"{label} must be true or false.",
                    details=f"Received {value!r}.",
                )
            out[key] = value
        elif kind == "int_tuple":
            out[key] = list(
                _as_int_tuple(
                    value,
                    label,
                    int(spec["length"]),
                    spec.get("min"),
                    spec.get("max"),
                )
            )
        else:
            raise LabError(f"Unsupported parameter type {kind!r}.")
    return out


def _normalise_stages(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        raise LabError("Pipeline must be a list of stages.")
    if len(raw) > MAX_STAGES:
        raise LabError(f"Pipeline has too many stages (max {MAX_STAGES}).")
    stages: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise LabError(f"Pipeline stage {index + 1} is not an object.")
        stage_id = item.get("id")
        if not isinstance(stage_id, str) or not STAGE_ID_RE.match(stage_id):
            raise LabError(
                f"Pipeline stage {index + 1} has an invalid id.",
                suggestion="Reload the page and rebuild the pipeline.",
            )
        if stage_id in seen:
            raise LabError(f"Duplicate stage id {stage_id!r}.")
        seen.add(stage_id)
        operation = item.get("operation")
        op = OP_INDEX.get(operation)
        if op is None:
            raise LabError(
                f"Unknown operation {operation!r} at position {index + 1}.",
                suggestion="Only operations listed in the catalog are supported.",
            )
        enabled = item.get("enabled", True)
        if not isinstance(enabled, bool):
            raise LabError(f"Stage {index + 1}: enabled must be true or false.")
        input_mode = item.get("input", "auto")
        if input_mode not in {"auto", "original"} and not isinstance(input_mode, str):
            raise LabError(f"Stage {index + 1}: invalid input selection.")
        stage: dict[str, Any] = {
            "id": stage_id,
            "index": index,
            "category": op["category"],
            "operation": op["id"],
            "label": op["name"],
            "short_name": op.get("short_name", op["name"]),
            "enabled": enabled,
            "input": input_mode,
            "op": op,
        }
        if op["category"] == "feature":
            raw_families = item.get("families")
            if raw_families is None:
                raw_families = [
                    {"id": family["id"], "params": {}}
                    for family in FEATURE_FAMILIES
                    if family["default_enabled"]
                ]
            if not isinstance(raw_families, list) or not raw_families:
                raise LabError(
                    "Feature extraction needs at least one enabled feature family."
                )
            family_index = {family["id"]: family for family in FEATURE_FAMILIES}
            families: list[dict[str, Any]] = []
            family_seen: set[str] = set()
            for family_item in raw_families:
                if not isinstance(family_item, dict):
                    raise LabError("Each feature family must be an object.")
                fid = family_item.get("id")
                if fid not in family_index:
                    raise LabError(f"Unknown feature family {fid!r}.")
                if fid in family_seen:
                    raise LabError(f"Feature family {fid!r} is listed twice.")
                family_seen.add(fid)
                family = family_index[fid]
                families.append(
                    {
                        "id": fid,
                        "name": family["name"],
                        "params": _validate_params(
                            family["params"], family_item.get("params", {})
                        ),
                    }
                )
            stage["families"] = families
            stage["params"] = {}
        else:
            stage["params"] = _validate_params(op["params"], item.get("params", {}))
        stages.append(stage)
    return stages


# ---------------------------------------------------------------------------
# Artifacts and input resolution
# ---------------------------------------------------------------------------
@dataclass
class Artifact:
    stage_id: str
    label: str
    kind: str
    data: Any
    ports: list[str]
    primary_url: str | None = None
    note: str | None = None


def _port_data(artifact: Artifact, port: str) -> Any:
    if artifact.kind == "segresult":
        result = artifact.data
        if port == "segresult":
            return result
        if port == "image":
            return result.img
        if port == "model":
            return result.model
        if port == "mask":
            return result.G
    return artifact.data


def _accepted_ports(op: dict[str, Any]) -> list[str]:
    return [accept["port"] for accept in op["accepts"]]


def _compatible_port(artifact: Artifact, accepted: list[str]) -> str | None:
    for port in accepted:
        if port in artifact.ports:
            return port
    return None


def _resolve_input(
    stage: dict[str, Any],
    prior: list[Artifact],
    by_id: dict[str, Artifact],
    original: Artifact,
) -> tuple[Artifact, str, dict[str, Any]]:
    op = stage["op"]
    accepted = _accepted_ports(op)
    mode = stage["input"]

    if mode == "original":
        artifact, port = original, "image"
        note = "Explicitly selected the untouched original image."
    elif mode == "auto":
        artifact = None
        port = None
        for candidate in reversed(prior):
            matched = _compatible_port(candidate, accepted)
            if matched is not None:
                artifact, port = candidate, matched
                break
        if artifact is None:
            labels = ", ".join(PORT_LABELS.get(p, p) for p in accepted)
            raise InputCompatibilityError(
                f"{stage['label']} cannot find a compatible upstream output.",
                details=(
                    f"It accepts: {labels}. Nothing earlier in the pipeline produces one "
                    "of those ports."
                ),
                suggestion=(
                    "Add the required upstream operation (for example color_maps() before "
                    "binarize(), or segment() before ring_validity()), or select the "
                    "original image as input where that is compatible."
                ),
            )
        note = "Auto: nearest upstream stage that provides a compatible output."
    else:
        artifact = by_id.get(mode)
        if artifact is None:
            earlier = stage.get("_prior_ids", set())
            if mode in earlier:
                raise InputCompatibilityError(
                    f"The selected input stage {mode!r} was not executed successfully.",
                    suggestion="Pick another input, or enable/fix the upstream stage.",
                )
            raise InputCompatibilityError(
                f"Selected input stage {mode!r} is not earlier in the pipeline.",
                suggestion="Choose Original, Auto, or a stage above this one.",
            )
        port = _compatible_port(artifact, accepted)
        if port is None:
            produced = ", ".join(PORT_LABELS.get(p, p) for p in artifact.ports)
            accepts = ", ".join(PORT_LABELS.get(p, p) for p in accepted)
            raise InputCompatibilityError(
                f"{stage['label']} cannot accept the output of {artifact.label}.",
                details=(
                    f"That stage produced: {produced}. This stage accepts: {accepts}."
                ),
                suggestion=(
                    "Choose a compatible earlier stage, select Original, or use Auto so "
                    "the engine picks the nearest compatible output."
                ),
            )
        note = "Explicit input selection."

    if artifact.kind == "segresult" and port == "image":
        note += (
            " Uses SegResult.img (the 128x128 BGR image inside the structured result); "
            "the masks remain available in that stage's results."
        )
    if artifact.kind == "segresult" and port == "model":
        note += " Uses SegResult.model."
    if artifact.kind == "segresult" and port == "mask":
        note += " Uses SegResult.G (the full geometric mask)."

    record = {
        "mode": mode,
        "stage_id": artifact.stage_id,
        "label": artifact.label,
        "port": port,
        "port_label": PORT_LABELS.get(port, port),
        "note": note,
        "url": artifact.primary_url,
    }
    return artifact, port, record


# ---------------------------------------------------------------------------
# Visual helpers (visualisation only, not processing algorithms)
# ---------------------------------------------------------------------------
def _model_overlay(model: dict[str, Any] | None, points: np.ndarray | None = None) -> np.ndarray:
    canvas = np.zeros((SEG_S, SEG_S, 3), np.uint8)
    if points is not None and len(points):
        for x, y in np.asarray(points).astype(int):
            if 0 <= x < SEG_S and 0 <= y < SEG_S:
                canvas[y, x] = (70, 150, 255)
    if model:
        if model.get("type") == "circle":
            cx, cy = model["c"]
            cv2.circle(
                canvas,
                (int(round(cx)), int(round(cy))),
                int(round(model["r"])),
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.drawMarker(
                canvas,
                (int(round(cx)), int(round(cy))),
                (0, 255, 0),
                cv2.MARKER_CROSS,
                8,
                1,
            )
        elif model.get("type") == "triangle":
            verts = np.asarray(model["verts"], dtype=np.float32).round().astype(np.int32)
            cv2.polylines(canvas, [verts], True, (0, 255, 0), 1, cv2.LINE_AA)
    else:
        cv2.putText(
            canvas,
            "no model",
            (8, SEG_S // 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 180, 255),
            1,
            cv2.LINE_AA,
        )
    return canvas


def _points_overlay(points: np.ndarray) -> np.ndarray:
    canvas = np.zeros((SEG_S, SEG_S, 3), np.uint8)
    for x, y in np.asarray(points).astype(int):
        if 0 <= x < SEG_S and 0 <= y < SEG_S:
            canvas[y, x] = (255, 255, 255)
    return canvas


def _segmentation_meta(
    result: Any,
    exp_id: str,
    prefix: str,
    outdir: Path,
    images: list[dict[str, Any]],
) -> dict[str, Any]:
    overlay_url = _save_bgr(
        outdir,
        exp_id,
        f"{prefix}_overlay",
        debug_overlay(result),
        images,
        "Original + G boundary overlay",
        key="overlay",
        kind="overlay",
    )
    img_url = _save_bgr(
        outdir,
        exp_id,
        f"{prefix}_img",
        result.img,
        images,
        "SegResult.img (working image)",
        key="img",
    )
    g_url = _save_mask(
        outdir, exp_id, f"{prefix}_G", result.G, images, "G mask", key="G"
    )
    inner_url = _save_mask(
        outdir, exp_id, f"{prefix}_inner", result.inner, images, "inner mask", key="inner"
    )
    v_url = _save_float_map(
        outdir, exp_id, f"{prefix}_V", result.V, images, "V validity map", key="V"
    )
    gray_url = _save_float_map(
        outdir,
        exp_id,
        f"{prefix}_gray_norm",
        result.gray_norm,
        images,
        "gray_norm",
        key="gray_norm",
    )
    _write_json(
        outdir / f"{prefix}_ring_vis.json",
        {"sectors": int(N_SECTORS), "weights": np.asarray(result.ring_vis).tolist()},
    )
    _write_json(outdir / f"{prefix}_model.json", result.model)
    return {
        "shape": result.shape,
        "color": result.color,
        "confidence": float(result.confidence),
        "model": _jsonable(result.model),
        "model_url": _url(exp_id, f"{prefix}_model.json"),
        "ring_vis": [float(v) for v in np.asarray(result.ring_vis).ravel()],
        "ring_sectors": int(N_SECTORS),
        "fields": {
            "overlay": overlay_url,
            "img": img_url,
            "G": g_url,
            "inner": inner_url,
            "V": v_url,
            "gray_norm": gray_url,
        },
    }


def _cmask_for_result(result: Any) -> np.ndarray:
    red, blue = color_maps(result.img)
    mr, mb = binarize(red), binarize(blue)
    if result.color == "red":
        return mr
    if result.color == "blue":
        return mb
    return mr if mr.sum() >= mb.sum() else mb


def _artifact_outputs(
    artifact: Artifact,
    segmentation: dict[str, Any] | None = None,
    feature: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Describe every port an artifact exposes, with a UI-friendly preview URL."""
    metrics = metrics or {}
    outputs: list[dict[str, Any]] = []

    def add(port: str, label: str, url: str | None, note: str | None = None) -> None:
        outputs.append(
            {
                "port": port,
                "label": label,
                "url": url,
                "note": note,
            }
        )

    if artifact.kind == "segresult" and segmentation:
        fields = segmentation.get("fields", {})
        add("segresult", "SegResult (overlay)", fields.get("overlay"))
        add("image", "image (SegResult.img)", fields.get("img"), "128x128 working crop")
        add("mask", "mask (SegResult.G)", fields.get("G"), "full geometric mask")
        add("model", "geometry model", segmentation.get("model_url"))
        add("inner", "inner mask", fields.get("inner"))
        add("V", "V validity map", fields.get("V"))
        add("gray_norm", "gray_norm", fields.get("gray_norm"))
    elif artifact.kind == "colormaps":
        data = artifact.data or {}
        add("colormaps", "redness map", data.get("red_url"))
        add("colormaps", "blueness map", data.get("blue_url"))
    elif artifact.kind == "features" and feature:
        add(
            "features",
            f"feature vector ({feature.get('total', 0)})",
            feature.get("vector_url"),
        )
        add("features", "feature vector CSV", feature.get("csv_url"))
        for image_report in feature.get("families", []):
            viz = image_report.get("viz") or {}
            if viz.get("type") == "image":
                add("features", f"{image_report.get('name', 'feature')} visualisation", viz.get("url"))
    elif artifact.kind == "model":
        add("model", "geometry model", metrics.get("model_url") or artifact.primary_url)
    else:
        for port in artifact.ports:
            add(port, PORT_LABELS.get(port, port), artifact.primary_url)

    if not outputs:
        add(
            artifact.ports[0] if artifact.ports else artifact.kind,
            PORT_LABELS.get(artifact.ports[0] if artifact.ports else artifact.kind, artifact.kind),
            artifact.primary_url,
        )
    return outputs


# ---------------------------------------------------------------------------
# Operation execution
# ---------------------------------------------------------------------------
def _execute_operation(
    stage: dict[str, Any],
    input_artifact: Artifact,
    input_port: str,
    exp_id: str,
    outdir: Path,
    prefix: str,
) -> tuple[Artifact, dict[str, Any]]:
    op = stage["op"]
    data = _port_data(input_artifact, input_port)
    if op["category"] == "feature" and input_artifact.kind == "segresult":
        # Use SegResult.img as crop and SegResult.G as optional mask.
        result = input_artifact.data
        crop = np.asarray(result.img)
        mask = np.asarray(result.G)
    else:
        crop = np.asarray(data)
        mask = None
    images: list[dict[str, Any]] = []
    metrics: dict[str, Any] = {}
    notes: list[str] = []
    segmentation: dict[str, Any] | None = None
    feature: dict[str, Any] | None = None
    primary_url: str | None = None

    if op["id"] == "preprocess:pipeline":
        size = int(stage["params"]["size"])
        clean_overlays = bool(stage["params"]["clean_overlays"])
        result = preprocess_pipeline(
            np.array(data, copy=True),
            size=size,
            clean_overlays=clean_overlays,
        )
        primary_url = _save_bgr(
            outdir,
            exp_id,
            f"{prefix}_out",
            result,
            images,
            f"preprocess_pipeline(size={size}) output",
            key="output",
            kind="image",
        )
        metrics = {
            "pipeline": "preprocess_pipeline",
            "size": size,
            "clean_overlays": clean_overlays,
            "shape": list(result.shape),
            "dtype": str(result.dtype),
        }
        notes.append(
            "The team's real preprocess_pipeline() was called: optional overlay removal at "
            "native resolution, resize, LAB-L CLAHE and bilateral denoising."
        )
        if not clean_overlays:
            notes.append(
                "Overlay removal was disabled, so white glare circles and dark spots were "
                "left untouched."
            )
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="image",
            data=result,
            ports=["image"],
            primary_url=primary_url,
        )

    elif op["category"] == "preprocessing":
        size = int(stage["params"]["size"])
        method = op["operation"]
        result = preprocess(np.array(data, copy=True), size=size, method=method)
        primary_url = _save_bgr(
            outdir,
            exp_id,
            f"{prefix}_out",
            result,
            images,
            f"preprocess(method={method!r}, size={size}) output",
            key="output",
            kind="image",
        )
        metrics = {
            "method": method,
            "size": size,
            "shape": list(result.shape),
            "dtype": str(result.dtype),
        }
        notes.append(
            "The real preprocess() function was called with the configured size and "
            "method. It always returns a square BGR uint8 image."
        )
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="image",
            data=result,
            ports=["image"],
            primary_url=primary_url,
        )

    elif op["id"] == "segment":
        result = segment_module.segment(np.array(data, copy=True))
        segmentation = _segmentation_meta(result, exp_id, prefix, outdir, images)
        primary_url = segmentation["fields"]["overlay"]
        metrics = {
            "shape": result.shape,
            "color": result.color,
            "confidence": float(result.confidence),
            "model_type": result.model.get("type") if result.model else None,
            "ring_sectors": int(N_SECTORS),
            "working_resolution": int(SEG_S),
        }
        if result.shape == "fallback":
            notes.append(
                "segment() returned a fallback geometry. This is a valid result, not a "
                "crash; downstream diagnostics still receive the fallback SegResult."
            )
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="segresult",
            data=result,
            ports=["segresult", "image", "model", "mask"],
            primary_url=primary_url,
        )

    elif op["id"] == "color_maps":
        red, blue = color_maps(np.array(data, copy=True))
        red_url = _save_colormap(
            outdir,
            exp_id,
            f"{prefix}_red",
            red,
            images,
            "Redness map",
            channel=2,
            key="red",
        )
        blue_url = _save_colormap(
            outdir,
            exp_id,
            f"{prefix}_blue",
            blue,
            images,
            "Blueness map",
            channel=0,
            key="blue",
        )
        primary_url = red_url
        metrics = {
            "red_mean": float(np.mean(red)),
            "blue_mean": float(np.mean(blue)),
            "red_max": float(np.max(red)),
            "blue_max": float(np.max(blue)),
        }
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="colormaps",
            data={"red": red, "blue": blue, "red_url": red_url, "blue_url": blue_url},
            ports=["colormaps"],
            primary_url=primary_url,
        )

    elif op["id"] == "binarize":
        if input_artifact.kind != "colormaps":
            raise InputCompatibilityError(
                "binarize() needs the colour-map artifact produced by color_maps().",
                suggestion="Put color_maps() before binarize() and select its output.",
            )
        channel = stage["params"]["map"]
        cmap = data[channel]
        mask = binarize(cmap)
        primary_url = _save_mask(
            outdir,
            exp_id,
            f"{prefix}_mask",
            mask,
            images,
            f"binarize({channel} map) mask",
            key="mask",
        )
        area = float(mask.mean()) if mask.size else 0.0
        metrics = {
            "map": channel,
            "area_fraction": area,
            "pixels": int(mask.sum()),
        }
        if area < MIN_COLOR_AREA:
            notes.append(
                "The resulting mask is below the implementation's MIN_COLOR_AREA "
                "threshold; segment() would return a fallback for this mask."
            )
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="mask",
            data=mask,
            ports=["mask"],
            primary_url=primary_url,
        )

    elif op["id"] == "boundary_points":
        mask = np.asarray(data)
        points = boundary_points(mask)
        primary_url = _save_bgr(
            outdir,
            exp_id,
            f"{prefix}_points",
            _points_overlay(points),
            images,
            f"Boundary points ({len(points)})",
            key="points",
            kind="overlay",
        )
        metrics = {"point_count": int(len(points))}
        if len(points) < 30:
            notes.append(
                "Fewer than 30 boundary points. The circle/triangle fitters require more "
                "support and may return None."
            )
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="points",
            data=points,
            ports=["points"],
            primary_url=primary_url,
        )

    elif op["id"] in {"fit_circle", "fit_triangle"}:
        if input_port == "segresult":
            result = data
            mask = _cmask_for_result(result)
            points = boundary_points(mask)
            notes.append(
                "Points were re-derived from the SegResult with color_maps() + "
                "binarize() + boundary_points(), because a SegResult was supplied."
            )
        else:
            points = np.asarray(data)
        _write_json(outdir / f"{prefix}_points.json", points)
        if op["id"] == "fit_circle":
            if len(points) < 3:
                raise LabError(
                    "fit_circle() needs at least 3 boundary points.",
                    details=f"Only {len(points)} points were supplied.",
                    suggestion=(
                        "Check that the upstream boundary_points() stage produced a real "
                        "mask contour, or use segment() for the complete pipeline."
                    ),
                )
            model = fit_circle(
                points,
                iters=int(stage["params"]["iters"]),
                tol=float(stage["params"]["tol"]),
            )
        else:
            model = fit_triangle(points)
        overlay = _model_overlay(model, points)
        primary_url = _save_bgr(
            outdir,
            exp_id,
            f"{prefix}_fit",
            overlay,
            images,
            f"{op['id']} result",
            key="fit",
            kind="overlay",
        )
        if model is None:
            metrics = {"fitted": False, "point_count": int(len(points))}
            notes.append(
                f"{op['id']}() returned None: no plausible geometry satisfied the "
                "implementation's acceptance rules. Downstream render_G() cannot run "
                "from a None model."
            )
        else:
            metrics = {
                "fitted": True,
                "model_type": model.get("type"),
                "frac": float(model.get("frac", 0.0)),
                "coverage": float(model.get("cov", 0.0)),
                "point_count": int(len(points)),
            }
            _write_json(outdir / f"{prefix}_model.json", model)
            metrics["model_url"] = _url(exp_id, f"{prefix}_model.json")
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="model",
            data=model,
            ports=["model"],
            primary_url=primary_url,
        )

    elif op["id"] == "render_G":
        model = data
        if not model:
            raise LabError(
                "render_G() received no fitted model.",
                details=(
                    "The upstream fit returned None, so there is no circle or triangle "
                    "geometry to render."
                ),
                suggestion=(
                    "Inspect the upstream fit result, adjust its parameters, or use the "
                    "complete segment() stage instead."
                ),
            )
        mask = render_G(model)
        primary_url = _save_mask(
            outdir,
            exp_id,
            f"{prefix}_G",
            mask,
            images,
            "render_G() mask",
            key="G",
        )
        metrics = {
            "area_pixels": int(mask.sum()),
            "model_type": model.get("type"),
        }
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="mask",
            data=mask,
            ports=["mask"],
            primary_url=primary_url,
        )

    elif op["id"] == "ring_validity":
        if input_artifact.kind != "segresult":
            raise InputCompatibilityError(
                "ring_validity() needs a SegResult.",
                suggestion="Run segment() before ring_validity().",
            )
        result = data
        cmask = _cmask_for_result(result)
        vmap, weights = ring_validity(
            result.img, result.G, result.inner, cmask, result.model["c"]
        )
        primary_url = _save_float_map(
            outdir,
            exp_id,
            f"{prefix}_V",
            vmap,
            images,
            "V validity map (recomputed)",
            key="V",
        )
        _write_json(
            outdir / f"{prefix}_ring_vis.json",
            {"sectors": int(N_SECTORS), "weights": np.asarray(weights).tolist()},
        )
        metrics = {
            "sectors": int(N_SECTORS),
            "ring_vis": [float(v) for v in np.asarray(weights).ravel()],
            "mean_validity": float(vmap.mean()),
        }
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="maps",
            data={"V": vmap, "ring_vis": weights},
            ports=["maps"],
            primary_url=primary_url,
        )

    elif op["id"] == "local_norm":
        if input_artifact.kind != "segresult":
            raise InputCompatibilityError(
                "local_norm() needs a SegResult.",
                suggestion="Run segment() before local_norm().",
            )
        result = data
        gray = cv2.cvtColor(result.img, cv2.COLOR_BGR2GRAY)
        r_eq = float(np.sqrt(result.G.sum() / np.pi))
        sigma = max(r_eq / 3.0, 3.0)
        normalized = local_norm(gray, result.G, sigma)
        primary_url = _save_float_map(
            outdir,
            exp_id,
            f"{prefix}_gray_norm",
            normalized,
            images,
            "gray_norm (recomputed)",
            key="gray_norm",
        )
        metrics = {"sigma": float(sigma), "r_eq": r_eq, "mean": float(normalized.mean())}
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="maps",
            data={"gray_norm": normalized, "sigma": sigma},
            ports=["maps"],
            primary_url=primary_url,
        )

    elif op["id"] == "debug_overlay":
        if input_artifact.kind != "segresult":
            raise InputCompatibilityError(
                "debug_overlay() needs a SegResult.",
                suggestion="Run segment() before debug_overlay().",
            )
        out = debug_overlay(data)
        primary_url = _save_bgr(
            outdir,
            exp_id,
            f"{prefix}_overlay",
            out,
            images,
            "debug_overlay() output",
            key="overlay",
            kind="overlay",
        )
        metrics = {"shape": list(out.shape)}
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="image",
            data=out,
            ports=["image"],
            primary_url=primary_url,
        )

    elif op["category"] == "feature":
        feature, primary_url, feature_images = _execute_features(
            stage, np.asarray(crop), exp_id, outdir, prefix, mask=mask
        )
        images.extend(feature_images)
        metrics = {
            "total_features": feature["total"],
            "shape": feature["shape"],
            "families": [family["id"] for family in feature["families"]],
            "extraction_ms": feature["duration_ms"],
        }
        artifact = Artifact(
            stage_id=stage["id"],
            label=stage["label"],
            kind="features",
            data=feature,
            ports=["features"],
            primary_url=primary_url,
        )
    else:
        raise LabError(f"Operation {op['id']!r} is not implemented by the lab.")

    return artifact, {
        "images": images,
        "metrics": metrics,
        "notes": notes,
        "segmentation": segmentation,
        "feature": feature,
        "primary": primary_url,
        "outputs": _artifact_outputs(
            artifact, segmentation=segmentation, feature=feature, metrics=metrics
        ),
    }


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _execute_features(
    stage: dict[str, Any],
    crop: np.ndarray,
    exp_id: str,
    outdir: Path,
    prefix: str,
    mask: np.ndarray | None = None,
) -> tuple[dict[str, Any], str | None, list[dict[str, Any]]]:
    if crop.dtype != np.uint8 or crop.ndim != 3 or crop.shape[2] != 3:
        raise LabError(
            "Feature extraction expects a uint8 BGR image with 3 channels.",
            details=f"Got dtype={crop.dtype}, shape={crop.shape}.",
        )
    expected = (int(CROP_SIZE[0]), int(CROP_SIZE[1]))
    if crop.shape[:2] != expected:
        raise LabError(
            "Feature extraction requires a 128x128 crop.",
            details=(
                f"FeatureSet and its config are built around CROP_SIZE={expected}, but the "
                f"resolved input is {crop.shape[1]}x{crop.shape[0]}."
            ),
            suggestion=(
                "Add a preprocessing stage with size=128, or run segment() (which resizes "
                "to 128), before feature extraction. A HOG feature length also depends on "
                "the image size, so silently accepting another size would corrupt the "
                "family slices."
            ),
        )

    families = stage["families"]
    family_params = {family["id"]: family["params"] for family in families}
    hist_cfg = HistConfig(
        color_space=family_params.get("hist", {}).get("color_space", "rgb"),
        bins=tuple(family_params.get("hist", {}).get("bins", (16, 16, 16))),
        norm=family_params.get("hist", {}).get("norm", "none"),
    )
    hog_cfg = HoGConfig(
        orientations=int(family_params.get("hog", {}).get("orientations", 9)),
        pixels_per_cell=tuple(
            family_params.get("hog", {}).get("pixels_per_cell", (8, 8))
        ),
        cells_per_block=tuple(
            family_params.get("hog", {}).get("cells_per_block", (2, 2))
        ),
    )
    config = FeatureConfig(
        enabled=tuple(family["id"] for family in families),
        hist=hist_cfg,
        hog=hog_cfg,
        mask=mask,
    )

    started = time.perf_counter()
    try:
        feature_set = FeatureSet(config)
        vector = feature_set.extract_features(np.array(crop, copy=True), mask=mask)
    except Exception as exc:  # keep the original exception in the error chain
        raise LabError(
            "FeatureSet could not extract the requested features.",
            details=f"{type(exc).__name__}: {exc}",
            suggestion=(
                "Check the family parameters (e.g. HOG cells must fit the 128x128 crop) "
                "or disable the failing family."
            ),
        ) from exc
    duration_ms = (time.perf_counter() - started) * 1000.0

    images: list[dict[str, Any]] = []
    family_reports: list[dict[str, Any]] = []
    for family in families:
        fid = family["id"]
        sl = feature_set.feature_groups[fid]
        values = np.asarray(vector[sl], dtype=np.float32)
        report: dict[str, Any] = {
            "id": fid,
            "name": family["name"],
            "start": int(sl.start),
            "stop": int(sl.stop),
            "count": int(sl.stop - sl.start),
            "params": _jsonable(family["params"]),
            "stats": _stats(values),
            "viz": None,
        }
        if fid == "hist":
            try:
                hist = hist_features(np.array(crop, copy=True), hist_cfg, mask=mask)
                bins = tuple(hist_cfg.bins)
                labels = {
                    "rgb": ["R", "G", "B"],
                    "hsv": ["H", "S", "V"],
                    "lab": ["L", "a", "b"],
                }[hist_cfg.color_space]
                channels = []
                offset = 0
                for index, count in enumerate(bins):
                    channels.append(
                        {
                            "label": labels[index],
                            "values": [float(v) for v in hist[offset : offset + count]],
                        }
                    )
                    offset += count
                report["viz"] = {
                    "type": "hist",
                    "channels": channels,
                    "color_space": hist_cfg.color_space,
                    "norm": hist_cfg.norm,
                }
                _write_json(
                    outdir / f"{prefix}_hist.json",
                    {"bins": bins, "channels": channels},
                )
            except Exception as exc:
                report["viz_error"] = f"{type(exc).__name__}: {exc}"
        elif fid == "hog":
            try:
                _, visualisation = hog_features_with_visualization(
                    np.array(crop, copy=True), hog_cfg, mask=mask
                )
                vis = np.asarray(visualisation, dtype=np.float32)
                vmin, vmax = float(vis.min()), float(vis.max())
                if vmax > vmin:
                    vis_u8 = ((vis - vmin) / (vmax - vmin) * 255.0).astype(np.uint8)
                else:
                    vis_u8 = np.zeros_like(vis, dtype=np.uint8)
                vis_url = _save_bgr(
                    outdir,
                    exp_id,
                    f"{prefix}_hog_vis",
                    vis_u8,
                    images,
                    "HOG visualisation (skimage)",
                    key="hog_vis",
                    kind="map",
                )
                report["viz"] = {
                    "type": "image",
                    "url": vis_url,
                    "label": "skimage HOG visualisation",
                }
            except Exception as exc:
                report["viz_error"] = f"{type(exc).__name__}: {exc}"
        family_reports.append(report)

    vector_url = _url(exp_id, f"{prefix}_features.json")
    vector_csv_url = _url(exp_id, f"{prefix}_features.csv")
    _write_json(
        outdir / f"{prefix}_features.json",
        {
            "shape": [int(vector.shape[0])],
            "families": [
                {
                    "id": family["id"],
                    "name": family["name"],
                    "start": family["start"],
                    "stop": family["stop"],
                }
                for family in family_reports
            ],
            "values": [float(v) for v in vector],
        },
    )
    _write_vector_csv(outdir / f"{prefix}_features.csv", vector)

    count = int(vector.shape[0])
    if count:
        sample_idx = np.linspace(0, count - 1, min(180, count)).astype(int)
        sample = [float(vector[i]) for i in sample_idx]
    else:
        sample = []

    feature = {
        "total": count,
        "shape": [count],
        "duration_ms": duration_ms,
        "crop_size": [int(crop.shape[1]), int(crop.shape[0])],
        "families": family_reports,
        "stats": _stats(vector),
        "sample": sample,
        "vector_url": vector_url,
        "csv_url": vector_csv_url,
        "masks_supported": bool(mask is not None),
        "note": (
            "FeatureSet.extract_features() supports an optional mask argument. "
            "If provided, only pixels where the mask is non-zero are included in feature extraction."
        ),
    }
    primary = images[0]["url"] if images else None
    return feature, primary, images


# ---------------------------------------------------------------------------
# Experiment execution
# ---------------------------------------------------------------------------
def _decode_image(data: bytes) -> np.ndarray:
    buffer = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise LabError(
            "Could not decode the uploaded image.",
            suggestion="Use a valid PNG, JPG, or JPEG file.",
        )
    if image.ndim != 3 or image.shape[2] != 3:
        raise LabError(
            "Decoded image is not a 3-channel colour image.",
            details=f"Decoded shape: {image.shape}.",
        )
    return image


def _validate_upload(filename: str, data: bytes) -> None:
    if not filename:
        raise LabError("No file was uploaded.")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise LabError(
            f"Unsupported image type {suffix or '(none)'}.",
            suggestion="Upload a PNG, JPG, or JPEG image.",
        )
    if not data:
        raise LabError("The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise LabError(
            f"The uploaded file is larger than {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )


def _save_input_preview(
    artifact: Artifact,
    port: str,
    exp_id: str,
    outdir: Path,
    prefix: str,
) -> str | None:
    if port == "image":
        image = _port_data(artifact, port)
        if isinstance(image, np.ndarray) and image.ndim == 3:
            return _save_bgr(
                outdir,
                exp_id,
                f"{prefix}_input",
                image,
                [],
                "Resolved input image",
                kind="input",
            )
    if port == "mask":
        mask = _port_data(artifact, port)
        if isinstance(mask, np.ndarray) and mask.ndim == 2:
            return _save_mask(
                outdir,
                exp_id,
                f"{prefix}_input",
                mask,
                [],
                "Resolved input mask",
            )
    return artifact.primary_url


def run_experiment(
    image_bytes: bytes,
    filename: str,
    raw_pipeline: Any,
    *,
    source_meta: dict[str, Any] | None = None,
    batch: dict[str, Any] | None = None,
) -> dict[str, Any]:
    _validate_upload(filename, image_bytes)
    source = _decode_image(image_bytes)
    stages = _normalise_stages(raw_pipeline)

    exp_id = _new_experiment_id()
    final_dir = OUTPUTS_DIR / exp_id
    temp_dir = OUTPUTS_DIR / f".tmp-{exp_id}"
    temp_dir.mkdir(parents=True, exist_ok=False)

    started = time.perf_counter()
    try:
        original = np.array(source, copy=True)
        _write_png(temp_dir / "original.png", original)
        original_url = _url(exp_id, "original.png")
        if source_meta and source_meta.get("rel"):
            display_name = str(source_meta["rel"])[:300]
        else:
            display_name = Path(filename).name[:200] or "upload"

        manifest: dict[str, Any] = {
            "id": exp_id,
            "created_at": _now_iso(),
            "finished_at": None,
            "filename": display_name,
            "dataset": _jsonable(source_meta) if source_meta else None,
            "batch": _jsonable(batch) if batch else None,
            "source": {
                "width": int(source.shape[1]),
                "height": int(source.shape[0]),
                "channels": int(source.shape[2]),
                "dtype": str(source.dtype),
            },
            "original": {
                "url": original_url,
                "width": int(source.shape[1]),
                "height": int(source.shape[0]),
            },
            "stages": [],
            "execution_order": [],
            "summary": {},
            "notes": [
                "The uploaded original is stored once and never modified. Every operation "
                "receives its own copy.",
            ],
        }

        original_artifact = Artifact(
            stage_id="original",
            label="Original image",
            kind="image",
            data=original,
            ports=["image"],
            primary_url=original_url,
            note="Untouched uploaded image.",
        )
        artifacts: list[Artifact] = [original_artifact]
        by_id: dict[str, Artifact] = {"original": original_artifact}
        executed = 0
        success_count = 0
        error_count = 0
        disabled_count = 0

        for stage in stages:
            record: dict[str, Any] = {
                "stage_id": stage["id"],
                "order": stage["index"] + 1,
                "category": stage["category"],
                "operation": stage["operation"],
                "label": stage["label"],
                "short_name": stage["short_name"],
                "enabled": stage["enabled"],
                "params": _jsonable(
                    stage["families"] if stage["category"] == "feature" else stage["params"]
                ),
                "input": {"mode": stage["input"]},
                "status": "pending",
                "duration_ms": None,
                "images": [],
                "primary": None,
                "outputs": [],
                "metrics": {},
                "segmentation": None,
                "feature": None,
                "notes": [],
                "error": None,
                "exec_order": None,
            }
            if not stage["enabled"]:
                record["status"] = "disabled"
                record["notes"].append("Disabled by the user; the engine did not execute it.")
                disabled_count += 1
                manifest["stages"].append(record)
                continue

            executed += 1
            record["exec_order"] = executed
            stage["_prior_ids"] = {s["id"] for s in stages[: stage["index"]]}
            stage_started = time.perf_counter()
            try:
                input_artifact, input_port, input_record = _resolve_input(
                    stage, artifacts, by_id, original_artifact
                )
                input_url = _save_input_preview(
                    input_artifact,
                    input_port,
                    exp_id,
                    temp_dir,
                    f"stage_{stage['index'] + 1:02d}",
                )
                input_record["url"] = input_url
                record["input"] = input_record

                artifact, payload = _execute_operation(
                    stage,
                    input_artifact,
                    input_port,
                    exp_id,
                    temp_dir,
                    f"stage_{stage['index'] + 1:02d}",
                )
                duration_ms = (time.perf_counter() - stage_started) * 1000.0
                record.update(
                    {
                        "status": "success",
                        "duration_ms": duration_ms,
                        "images": payload["images"],
                        "primary": payload["primary"],
                        "outputs": _jsonable(payload["outputs"]),
                        "metrics": _jsonable(payload["metrics"]),
                        "segmentation": _jsonable(payload["segmentation"]),
                        "feature": _jsonable(payload["feature"]),
                        "notes": record["notes"] + payload["notes"],
                    }
                )
                artifact.stage_id = stage["id"]
                artifacts.append(artifact)
                by_id[stage["id"]] = artifact
                success_count += 1
                manifest["execution_order"].append(
                    {
                        "stage_id": stage["id"],
                        "order": record["order"],
                        "exec_order": executed,
                        "label": stage["label"],
                        "status": "success",
                        "duration_ms": duration_ms,
                    }
                )
            except Exception as exc:  # stage-level isolation
                duration_ms = (time.perf_counter() - stage_started) * 1000.0
                if isinstance(exc, LabError):
                    message = exc.message
                    details = exc.details
                    suggestion = exc.suggestion
                else:
                    message = f"{type(exc).__name__}: {exc}"
                    details = None
                    suggestion = (
                        "The stage failed while calling the project implementation. "
                        "Inspect the parameters and the upstream input."
                    )
                    traceback.print_exc()
                record.update(
                    {
                        "status": "error",
                        "duration_ms": duration_ms,
                        "error": {
                            "message": message,
                            "details": details,
                            "suggestion": suggestion,
                        },
                    }
                )
                error_count += 1
                manifest["execution_order"].append(
                    {
                        "stage_id": stage["id"],
                        "order": record["order"],
                        "exec_order": executed,
                        "label": stage["label"],
                        "status": "error",
                        "duration_ms": duration_ms,
                    }
                )
            manifest["stages"].append(record)

        total_ms = (time.perf_counter() - started) * 1000.0
        manifest["finished_at"] = _now_iso()
        manifest["summary"] = {
            "total_ms": total_ms,
            "executed": executed,
            "success": success_count,
            "errors": error_count,
            "disabled": disabled_count,
        }

        final = {
            "url": original_url,
            "label": "Original image",
            "stage_id": "original",
            "order": 0,
            "kind": "original",
        }
        for stage_record in reversed(manifest["stages"]):
            if stage_record.get("status") != "success":
                continue
            if stage_record.get("primary"):
                final = {
                    "url": stage_record["primary"],
                    "label": f"{stage_record.get('short_name') or stage_record.get('label')} output",
                    "stage_id": stage_record.get("stage_id"),
                    "order": stage_record.get("order"),
                    "kind": stage_record.get("category"),
                }
                break
        manifest["final"] = final

        _write_json(temp_dir / "manifest.json", manifest)
        os.replace(temp_dir, final_dir)
    except Exception:
        shutil.rmtree(temp_dir, ignore_errors=True)
        raise

    return manifest


# ---------------------------------------------------------------------------
# Experiment history
# ---------------------------------------------------------------------------
def get_experiment(exp_id: str) -> dict[str, Any]:
    if not is_valid_experiment_id(exp_id):
        raise LabError("Invalid experiment id.")
    path = OUTPUTS_DIR / exp_id / "manifest.json"
    if not path.is_file():
        raise LabError("Experiment not found.")
    return json.loads(path.read_text(encoding="utf-8"))


def _summary(manifest: dict[str, Any]) -> dict[str, Any]:
    summary = manifest.get("summary", {})
    return {
        "id": manifest.get("id"),
        "created_at": manifest.get("created_at"),
        "filename": manifest.get("filename"),
        "width": manifest.get("original", {}).get("width"),
        "height": manifest.get("original", {}).get("height"),
        "original_url": manifest.get("original", {}).get("url"),
        "stages": len(manifest.get("stages", [])),
        "success": summary.get("success", 0),
        "errors": summary.get("errors", 0),
        "disabled": summary.get("disabled", 0),
        "total_ms": summary.get("total_ms", 0.0),
    }


def list_experiments(limit: int = 100) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for path in OUTPUTS_DIR.iterdir():
        if not path.is_dir() or path.name.startswith("."):
            continue
        manifest_path = path / "manifest.json"
        if not manifest_path.is_file():
            continue
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            items.append(_summary(manifest))
        except Exception:
            continue
    items.sort(key=lambda item: item.get("created_at") or "", reverse=True)
    return items[:limit]


def delete_experiment(exp_id: str) -> None:
    if not is_valid_experiment_id(exp_id):
        raise LabError("Invalid experiment id.")
    path = OUTPUTS_DIR / exp_id
    if not path.is_dir():
        raise LabError("Experiment not found.")
    shutil.rmtree(path)


def clear_experiments() -> int:
    removed = 0
    for path in OUTPUTS_DIR.iterdir():
        if path.is_dir() and not path.name.startswith("."):
            shutil.rmtree(path, ignore_errors=True)
            removed += 1
    return removed
