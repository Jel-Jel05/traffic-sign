"""THE JSON:

Input/output are BGR uint8. The default only resizes to the shared IMG_SIZE.
See preprocessing.ipynb for measured choices methods are alternatives, not a stack.
"""

from functools import lru_cache

import cv2
import numpy as np

from traffic_sign.common import IMG_SIZE


@lru_cache(maxsize=1)
def _clahe():
    # Reuse the histogram processor instead of constructing it for every image. that is a new linrary I found
    # here I used tilegride to adjust the contast locally instead of the whole image as in the evidence analysis  we found 
    # blob of light or dark spots which might make the preprocess worse if not tiled 
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))


@lru_cache(maxsize=2)
def _gamma_lut(gamma):
    # here I am using gamma correction same equation as in the lecture to compare it with CLAHE
    return np.rint(255 * (np.arange(256) / 255.0) ** gamma).astype(np.uint8)


def _repair_salt_pepper(image):
    """Replace only isolated near-black/white outliers in smooth neighborhoods.

    Work at native resolution: upsampling turns one-pixel impulses into blobs.
    Continuous edges/strokes have mixed neighbors and usually fail this gate;
    an isolated real one-pixel mark remains inherently ambiguous.
    """
    out = image.copy()
    if min(image.shape[:2]) < 3:
        return out
    ring = np.ones((3, 3), np.uint8)
    ring[1, 1] = 0
    low = cv2.erode(image, ring)
    high = cv2.dilate(image, ring)
    median = cv2.medianBlur(image, 3)
    extreme = (image.min(axis=2) >= 245) | (image.max(axis=2) <= 10)
    smooth_neighbors = (high - low).max(axis=2) <= 40
    different = cv2.absdiff(image, median).max(axis=2) >= 60
    mask = extreme & smooth_neighbors & different
    mask[[0, -1], :] = False
    mask[:, [0, -1]] = False
    out[mask] = median[mask]
    return out


def preprocess(img_bgr, *, size=IMG_SIZE, method="none"):
    """Resize the full crop and optionally apply ONE mild treatment.

    method: 'none', 'clahe' (LAB L), 'white_balance' (bounded gray-world),
    'median' (3x3), 'exposure_gamma', 'local_gain', 'bilateral', 'salt_pepper',
    or 'median_native'. The last two denoise BEFORE resize; other treatments
    follow resize. See the notebook for measured results.
    Input pixels are never modified. Invalid inputs raise
    ValueError; image decoding and unreadable-file handling belong to the caller.
    """
    # simple validations 
    if (not isinstance(img_bgr, np.ndarray) or img_bgr.dtype != np.uint8
            or img_bgr.ndim != 3 or img_bgr.shape[2] != 3 or img_bgr.size == 0):
        raise ValueError("Expected a nonempty HxWx3 BGR uint8 image.")
    
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or size <= 0:
        raise ValueError("size must be a positive integer.")
    
    if method not in ("none", "clahe", "white_balance", "median",
                      "exposure_gamma", "local_gain", "bilateral", "salt_pepper",
                      "median_native"):
        raise ValueError(f"Unknown preprocessing method: {method!r}")

    if method == "salt_pepper":
        img_bgr = _repair_salt_pepper(img_bgr)
    elif method == "median_native":
        img_bgr = cv2.medianBlur(img_bgr, 3)

    height, width = img_bgr.shape[:2]
    if (height, width) == (size, size):
        out = img_bgr.copy()
    else:
        # law kbeer sa8ro (INTER_AREA) law so8nn 23mlo stretch (INTER_LINEAR) 3shan a7faz 3la details
        is_shrinking = height >= size and width >= size

        if is_shrinking:
            interpolation_method = cv2.INTER_AREA
        else:
            interpolation_method = cv2.INTER_LINEAR

        # Resize the image
        out = cv2.resize(img_bgr, (size, size), interpolation=interpolation_method)

    if method == "clahe":
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = _clahe().apply(lab[:, :, 0])
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)

    elif method == "white_balance":
        # here I am getting the mean of all channels then apply a gain to match small channel mean to the rest
        means = out.mean(axis=(0, 1))

        safe_means = np.maximum(means, 1.0)
        ideal_gains = means.mean() / safe_means
        # apply a threshold to not be less than 80 or more than 120 percent of the original value to avoid overexposure or underexposure
        gains = np.clip(ideal_gains, 0.8, 1.2)

        out = np.clip(out.astype(np.float32) * gains, 0, 255).astype(np.uint8)

    elif method == "median":
        out = cv2.medianBlur(out, 3)

    elif method == "bilateral":
        out = cv2.bilateralFilter(out, d=5, sigmaColor=25, sigmaSpace=2)

    elif method in ("exposure_gamma", "local_gain"):
        ycc = cv2.cvtColor(out, cv2.COLOR_BGR2YCrCb)
        light = ycc[:, :, 0]
        if method == "exposure_gamma":
            # Calculate the average brightness of the image
            level = float(light.mean())
            gamma = 0.75 if level < 60 else 1.25 if level > 180 else 1.0
            if gamma == 1.0:
                return out
            ycc[:, :, 0] = cv2.LUT(light, _gamma_lut(gamma))

        else:
            # A deliberately mild illumination-field experiment, not inpainting
            # or a full Retinex implementation. Zero-valued pixels stay zero.
            # Configurable compensation thresholds
            MIN_GAIN = 0.75
            MAX_GAIN = 1.50
            EPSILON_OFFSET = 10.0  # Prevents division by zero and dampens contrast swings

            #Convert luminance to float for math operations
            luma = light.astype(np.float32)

            # Estimate broad illumination field using scale-dependent blur
            blur_sigma = max(size / 8.0, 1.0)
            illumination = cv2.GaussianBlur(luma, ksize=(0, 0), sigmaX=blur_sigma)

            # Calculate dynamic gain to bring local light closer to global average
            target_brightness = illumination.mean() + EPSILON_OFFSET
            local_brightness = illumination + EPSILON_OFFSET
            gain = np.clip(target_brightness / local_brightness, MIN_GAIN, MAX_GAIN)

            # Apply correction, round, clamp to valid 8-bit bounds, and update Y-channel
            corrected_luma = np.clip(np.rint(luma * gain), 0, 255).astype(np.uint8)
            ycc[:, :, 0] = corrected_luma
        out = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return out
