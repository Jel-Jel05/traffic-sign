"""Gabor filter bank spatial energy extractor."""

from functools import lru_cache

import cv2
import numpy as np

from feature_extraction.config import GaborConfig


@lru_cache(maxsize=16)
def _gabor_kernels(
    orientations: int,
    wavelengths: tuple[float, ...],
) -> tuple[tuple[np.ndarray, np.ndarray], ...]:
    """Build cached (real, imaginary) Gabor kernel pairs."""
    kernels: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(int(orientations)):
        theta = k * np.pi / float(orientations)
        for lambd in wavelengths:
            sigma = 0.56 * float(lambd)
            ksize = max(3, int(round(4.0 * sigma)) | 1)
            real = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta, float(lambd), 0.5, psi=0.0, ktype=cv2.CV_32F
            )
            imag = cv2.getGaborKernel(
                (ksize, ksize), sigma, theta, float(lambd), 0.5, psi=np.pi / 2.0, ktype=cv2.CV_32F
            )
            kernels.append((real, imag))
    return tuple(kernels)


def gabor_features(
    crop: np.ndarray,
    cfg: GaborConfig,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Compute spatial mean and std of Gabor response magnitudes.

    Args:
        crop: uint8 (H, W, 3) BGR or (H, W) grayscale image.
        cfg: Gabor filter bank configuration.
        mask: optional uint8 (H, W) binary mask; non-zero pixels are included.

    Returns:
        1D float32 vector of length ``orientations * len(wavelengths) * grid * grid * 2``.
    """
    if crop.ndim == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    else:
        gray = np.asarray(crop, dtype=np.float32)
        if gray.max() > 1.0:
            gray = gray / 255.0

    include = None
    if mask is not None:
        mask_arr = np.asarray(mask)
        if mask_arr.shape != gray.shape:
            raise ValueError(
                f"Mask shape {mask_arr.shape} does not match crop shape {gray.shape}."
            )
        include = mask_arr != 0

    grid = max(1, int(cfg.grid))
    row_slices = np.array_split(np.arange(gray.shape[0]), grid)
    col_slices = np.array_split(np.arange(gray.shape[1]), grid)
    kernels = _gabor_kernels(cfg.orientations, tuple(float(w) for w in cfg.wavelengths))

    values: list[float] = []
    for real_k, imag_k in kernels:
        resp_r = cv2.filter2D(gray, cv2.CV_32F, real_k)
        resp_i = cv2.filter2D(gray, cv2.CV_32F, imag_k)
        mag = np.hypot(resp_r, resp_i)
        for rows in row_slices:
            for cols in col_slices:
                if rows.size == 0 or cols.size == 0:
                    values.extend((0.0, 0.0))
                    continue
                cell = mag[np.ix_(rows, cols)]
                if include is not None:
                    vals = cell[include[np.ix_(rows, cols)]]
                else:
                    vals = cell.ravel()
                if vals.size == 0:
                    values.extend((0.0, 0.0))
                else:
                    values.append(float(vals.mean()))
                    values.append(float(vals.std()))

    return np.nan_to_num(
        np.asarray(values, dtype=np.float32),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

