"""Layered hybrid segmenter: use the primary fit when confident, else the hull fit."""
from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from hybrid_common import S, SegResult, as_bgr128          # noqa: E402,F401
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
    """Public segmentation interface: return the layered hybrid ``SegResult``.

    Other modules (feature extraction, visualization, the pipeline lab) call
    this function and expect the full result object (``G``, ``inner``,
    ``gray_norm``, ``model``, ``shape``, ``confidence``, ...). ``analyze`` is
    kept as the internal implementation of the primary -> hull dispatch.
    """
    return analyze(bgr)
