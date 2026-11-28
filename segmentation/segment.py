"""Layered hybrid segmenter: use the primary fit when confident, else the hull fit."""
from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from hybrid_common import S, as_bgr128                     # noqa: E402
from hybrid_fit import analyze as fit_analyze              # noqa: E402
from hybrid_primary import MIN_CONF, analyze as primary_analyze  # noqa: E402


def analyze(bgr, *, min_confidence=MIN_CONF):
    """Trust the primary stage when confident; else use the hull fit."""
    img = as_bgr128(bgr)

    # A failed primary stage should not fail the pipeline.
    try:
        primary = primary_analyze(img)
    except Exception:
        primary = None

    if (primary is not None
            and str(getattr(primary, "shape", "fallback")) != "fallback"
            and float(getattr(primary, "confidence", 0.0) or 0.0) >= min_confidence):
        return primary

    return fit_analyze(img)


def segment(bgr):
    """Template contract: return (crop_bgr 128x128, mask uint8)."""
    result = analyze(bgr)
    mask = np.zeros((S, S), np.uint8)
    cmask = getattr(result, "cmask", None)
    if cmask is not None:
        mask = (np.asarray(cmask) > 0).astype(np.uint8) * 255
    else:
        mask = (np.asarray(result.G) > 0).astype(np.uint8) * 255

    G = (np.asarray(result.G) > 0).astype(np.uint8)
    x, y, w, h = cv2.boundingRect(G)
    if result.shape == "fallback" or w < 8 or h < 8:
        return np.asarray(result.img, dtype=np.uint8).copy(), mask
    crop = cv2.resize(np.asarray(result.img)[y:y + h, x:x + w], (S, S),
                      interpolation=cv2.INTER_AREA)
    return crop, mask
