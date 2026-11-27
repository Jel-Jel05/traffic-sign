"""Loading and plotting helpers for canonical-crop verification."""

from pathlib import Path

import cv2
import numpy as np

from common import CLASS_NAMES, IMG_SIZE, list_pngs
from feature_extraction.canonical import normalize_sign
from segmentation.segment import segment


def discover_dataset_samples(root: str | Path, per_class: int = 3) -> list[tuple[str, np.ndarray, int, object]]:
    """Load representative files across all five classes without embedding logic in notebooks."""
    root = Path(root)
    records = []

    for label, name in CLASS_NAMES.items():
        directory = root / str(label)
        if not directory.is_dir():
            continue
        names = list_pngs(directory)
        if not names:
            continue

        chosen = names
        if len(chosen) > per_class:
            rng = np.random.default_rng(42 + label)
            chosen = [chosen[i] for i in rng.choice(len(chosen), per_class, replace=False)]

        for filename in chosen:
            path = directory / filename
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is not None:
                records.append((str(path), image, label, name))

    return records


def prepare_canonical_sample(image: np.ndarray, cfg) -> tuple[object, object]:
    """Run segmentation and canonical normalization for one image."""
    seg_result = segment(image)
    canonical = normalize_sign(image, seg_result, cfg)
    return seg_result, canonical


def overlay_original(image: np.ndarray, seg_result) -> np.ndarray:
    """Copy of the 128×128 input with G contour and fitted triangle vertices overlaid."""
    out = cv2.resize(image, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).copy()

    G = np.asarray(seg_result.G)
    if G.shape != out.shape[:2]:
        G = cv2.resize(G.astype(np.uint8), (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
    contours, _ = cv2.findContours((G > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 255, 0), 1)

    model = getattr(seg_result, "model", {}) or {}
    if getattr(seg_result, "shape", "") == "triangle" and "verts" in model:
        vertices = np.asarray(model["verts"], dtype=np.float32).reshape(-1, 2)
        for i, point in enumerate(vertices):
            x, y = int(round(point[0])), int(round(point[1]))
            cv2.circle(out, (x, y), 4, (0, 0, 255), -1)
            cv2.putText(out, str(i + 1), (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    return out


def plot_canonical_grid(records: list[tuple[str, np.ndarray, int, object]], cfg, max_images: int = 12):
    """Create a matplotlib figure for a caller to display or save."""
    import matplotlib.pyplot as plt

    records = records[:max_images]
    columns = 4
    rows = max(1, len(records))
    fig, axes = plt.subplots(rows, columns, figsize=(14, 3.6 * rows), squeeze=False)

    for row, (path, image, label, name) in enumerate(records):
        seg_result, canonical = prepare_canonical_sample(image, cfg)
        original_overlay = overlay_original(image, seg_result)

        panels = [
            (original_overlay[..., ::-1], "Original / G / vertices"),
            (canonical.sign[..., ::-1], f"Canonical sign {canonical.sign.shape[:2]}"),
            (canonical.inner, f"Canonical inner {canonical.inner.shape}"),
            (canonical.left_digit, f"Left digit {canonical.left_digit.shape}"),
        ]

        for column, (panel, title) in enumerate(panels):
            ax = axes[row, column]
            if column == 3:
                ax.imshow(panel, cmap="gray", vmin=0, vmax=1)
            else:
                ax.imshow(panel)
            ax.set_title(f"{name}\n{title}", fontsize=9)
            ax.axis("off")

        axes[row, 0].set_ylabel(Path(path).name, fontsize=8)

    for ax in axes.ravel():
        if not ax.has_data():
            ax.axis("off")

    fig.tight_layout()
    return fig
