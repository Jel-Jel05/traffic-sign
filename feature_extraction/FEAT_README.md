# Feature Extraction

This module turns a segmented traffic-sign crop into a fixed-length numeric feature vector that a classifier can consume. It is intentionally small and extensible: each feature type is a plain function registered by name, and `FeatureSet` concatenates the enabled groups in a deterministic order.

All crops are expected to be **uint8, shape `(H, W, 3)`, BGR** (OpenCV channel order), as produced by the segmentation step.

Feature extraction optionally accepts a `mask` (uint8, same spatial shape as the crop). When a mask is provided, **pixel-level extractors** (histogram) count only pixels where the mask is non-zero, and **gradient-based extractors** (HOG) zero out non-mask pixels before computing gradients. Passing `mask=None` (the default) preserves the original full-crop behaviour.

## Folder structure

```
traffic-sign/feature_extraction/
├── __init__.py              # package marker (empty)
├── config.py                # CROP_SIZE and frozen config dataclasses
├── feature_set.py           # EXTRACTORS registry + FeatureSet pipeline
├── FEAT_README.md           # this file
├── implementations/
│   ├── __init__.py          # package marker (empty)
│   └── histogram.py         # color histogram extractor
└── notebooks/
    └── 1_test_histogram.ipynb   # manual exploration / validation of the histogram extractor
```

## Config

`config.py` defines the shared constants and immutable (frozen) configuration objects.

### `CROP_SIZE`

```python
CROP_SIZE: tuple[int, int] = (128, 128)   # (H, W) produced by segmentation
```

Crops are `uint8`, shape `(H, W, 3)`, BGR. This is the single place where that contract is stated.

### `HistConfig`

Configuration for the color histogram feature.

| Field | Type | Default | Description |
|---|---|---|---|
| `color_space` | `str` | `"rgb"` | Color space to compute the histogram in: `"rgb"`, `"hsv"`, or `"lab"` |
| `bins` | `tuple[int, int, int]` | `(16, 16, 16)` | Number of bins per channel |
| `norm` | `str` | `"none"` | Normalization: `"l1"`, `"l2"`, or `"none"` |

### `HistConfig`

Configuration for the color histogram extractor. Supports an optional mask; pixels where the mask is zero are excluded from each channel histogram.

### `HoGConfig`

Configuration for the HOG extractor. Supports an optional mask; non-mask pixels are set to 0 before gradients are computed, so boundary gradients carry no sign signal.

### `MaskConfig`

Optional mask configuration. `apply=True` applies the provided mask; `source` can be `"auto"` or an upstream stage id. A `None` mask uses the full crop.

### `FeatureConfig`

Top-level configuration that selects which feature groups are active and holds their settings.

| Field | Type | Default | Description |
|---|---|---|---|
| `enabled` | `tuple[str, ...]` | `("hist", "hog")` | Enabled extractors; the tuple order is the concatenation order in the final vector |
| `hist` | `HistConfig` | `HistConfig()` | Settings for the histogram group |
| `hog` | `HoGConfig` | `HoGConfig()` | Settings for the HOG group |
| `mask` | `Optional[MaskConfig]` | `None` | Optional mask configuration; `None` preserves full-crop behaviour |

Helpers:

- `to_dict()` — returns the config as a nested plain `dict` (`dataclasses.asdict`).
- `from_dict(d)` — rebuilds a `FeatureConfig` from that `dict`.

### `DEFAULT_CONFIG`

```python
DEFAULT_CONFIG = FeatureConfig()
```

With the defaults, the histogram uses RGB, `16` bins per channel, and no normalization, producing a **48-dimensional** vector (`16 + 16 + 16`).

> Config objects are frozen, so create a new instance instead of mutating one:
> ```python
> from config import FeatureConfig, HistConfig
>
> cfg = FeatureConfig(
>     enabled=("hist",),
>     hist=HistConfig(color_space="hsv", bins=(8, 8, 8), norm="l2"),
> )
> ```

## Feature Set

`feature_set.py` exposes the `EXTRACTORS` registry and the `FeatureSet` class.

### `EXTRACTORS`

```python
EXTRACTORS: dict[str, Callable[[np.ndarray, Any, np.ndarray | None], np.ndarray]] = {
    "hist": hist_features,
    "hog": hog_features,
}
```

Each entry maps a **feature name** to a function `extractor(crop, cfg, mask=None) -> 1D np.ndarray`. A name must match a field on `FeatureConfig` (for example, `"hist"` uses `config.hist`), so adding a group means adding both a registry entry and a config field.

### `FeatureSet`

`FeatureSet(config=DEFAULT_CONFIG)` validates the requested names and measures each group's size once, so the object can be built once and reused for every image.

| Member | Description |
|---|---|
| `__init__(config)` | Raises `ValueError` for unknown feature names or names without a matching `FeatureConfig` field. Measures group slices on a blank crop. |
| `__len__()` | Length of the full concatenated feature vector. |
| `extract_features(crop, mask=None)` | Validates the crop, runs every enabled extractor in `config.enabled` order, concatenates, and returns a 1D `float32` vector. If `mask` is provided, only non-zero mask pixels are used. |
| `extract_features_batch(crops)` | Runs `extract_features` over a sequence and returns an `(N, len(self))` `float32` matrix. Returns an empty `(0, len(self))` array for no crops. |
| `feature_groups` | `dict[str, slice]` mapping each enabled feature name to its slice in the final vector, useful for inspection or ablations. |

Crop validation (`_check_crop`) rejects anything that is not `uint8` with shape `(H, W, 3)` and raises `ValueError`.

Usage:

```python
import sys
sys.path.insert(0, "traffic-sign/feature_extraction")

from config import DEFAULT_CONFIG
from feature_set import FeatureSet

feature_set = FeatureSet(DEFAULT_CONFIG)
print(len(feature_set))              # 48 with defaults
print(feature_set.feature_groups)    # {'hist': slice(0, 48, None)}

vec = feature_set.extract_features(crop_bgr)          # (48,) float32
vec_masked = feature_set.extract_features(crop_bgr, mask=seg.G)  # float32
batch = feature_set.extract_features_batch(crops)     # (N, 48) float32
```


## Implementations

Feature extractors live in `implementations/`. Each file is a standalone function, which keeps them easy to test and reuse independently of `FeatureSet`.

### `implementations/histogram.py` — `hist_features(crop, cfg)`

Computes a per-channel color histogram and concatenates the channels into one vector.

1. **Color conversion** — converts the BGR crop according to `cfg.color_space`:
   - `"rgb"` → channel reversal (`crop[..., ::-1]`)
   - `"hsv"` → `cv2.COLOR_BGR2HSV`
   - `"lab"` → `cv2.COLOR_BGR2Lab`
   - anything else raises `ValueError`
2. **Histogram** — for each of the 3 channels, computes a histogram over `range=(0, 256)` with `cfg.bins[channel]` bins (`density=False`).
3. **Concatenate** — joins the three histograms and casts to `float32`.
4. **Normalize** — applies `cfg.norm`:
   - `"l1"` → divide by sum (`+1e-6` for safety)
   - `"l2"` → divide by L2 norm (`+1e-6`)
   - `"none"` → leave raw counts
   - anything else raises `ValueError`

Returns a 1D `float32` array of length `sum(cfg.bins)` (48 with defaults).

## Notebooks

The `notebooks/` folder is for **testing how the implementations work** — exploration and sanity checks, not production code.
