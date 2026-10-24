"""
Shared image-quality measurements used to compare datasets (train vs clean test vs augmented test).
Same definitions as Phase 1 so numbers are directly comparable.
"""
from __future__ import annotations

import cv2
import numpy as np


# WHAT are we measuring? Brightness, sharpness and possible defects.
# Keep the metric names the same because the reports already use them.
def measure(image: np.ndarray) -> dict:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    height, width = gray.shape
    luminance = gray.astype(np.float64)
    metrics = {"w": width, "h": height, "min_side": min(height, width), "meanY": luminance.mean(), "stdY": luminance.std(),
         "clip_hi": float((gray >= 250).mean()), "meanS": float(hsv[..., 1].mean()),
         "glare_frac": float(((hsv[..., 2] >= 240) & (hsv[..., 1] < 30)).mean())}
    gray_64 = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
    metrics["lapvar64"] = float(cv2.Laplacian(gray_64, cv2.CV_64F).var())
    metrics["sharp_norm"] = metrics["lapvar64"] / (luminance.var() + 1e-6)
    dx = np.diff(gray.astype(int), axis=1) == 0
    dy = np.diff(gray.astype(int), axis=0) == 0
    metrics["eq_neigh_frac"] = float((dx.mean() + dy.mean()) / 2)
    metrics["edge_row_const"] = float(min(gray[0].std(), gray[-1].std(), gray[:, 0].std(), gray[:, -1].std()))
    
    # dark texture-free occluder
    median_brightness = np.median(gray)
    dark = (gray < min(45, 0.5 * median_brightness)).astype(np.uint8)
    component_count, component_labels, component_stats, _ = cv2.connectedComponentsWithStats(dark, 8)
    occluder_fraction = 0.0
    if component_count > 1:
        largest_component = 1 + int(np.argmax(component_stats[1:, cv2.CC_STAT_AREA]))
        if gray[component_labels == largest_component].std() < 12:
            occluder_fraction = component_stats[largest_component, cv2.CC_STAT_AREA] / (height * width)
    metrics["occluder_frac"] = float(occluder_fraction)
    
    # Immerkaer noise
    noise_kernel = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float64)
    filtered_luminance = cv2.filter2D(luminance, -1, noise_kernel)[1:-1, 1:-1]
    metrics["noise_sigma"] = float(np.sqrt(np.pi / 2) * np.abs(filtered_luminance).sum() / (6 * (width - 2) * (height - 2)))
    
    # chroma noise: mean abs difference of a/b channels from their median-filtered version
    lab_image = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    chroma_channels = lab_image[..., 1:].astype(np.int16)
    metrics["chroma_noise"] = float(np.abs(chroma_channels - cv2.medianBlur(lab_image, 3)[..., 1:].astype(np.int16)).mean())
    return metrics


def flags(df):
    """Add the boolean flags used in the Phase 1 report."""
    df = df.copy()
    df["is_dark"] = df.meanY < 60
    df["is_very_dark"] = df.meanY < 35
    df["is_bright"] = df.meanY > 180
    df["is_overexp"] = df.clip_hi > 0.05
    df["is_lowcon"] = df.stdY < 20
    df["def_occluder"] = df.occluder_frac > 0.06
    df["def_pixelated"] = df.eq_neigh_frac > 0.45
    df["const_edge"] = df.edge_row_const < 1
    df["glare_gt10"] = df.glare_frac > 0.10
    return df


FLAG_COLS = ["is_dark", "is_very_dark", "is_bright", "is_overexp", "is_lowcon",
             "def_occluder", "def_pixelated", "const_edge", "glare_gt10"]
NUM_COLS = ["meanY", "stdY", "meanS", "sharp_norm", "noise_sigma", "chroma_noise", "min_side"]
