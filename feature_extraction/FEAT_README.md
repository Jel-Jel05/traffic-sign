# Feature Extraction

This module turns a traffic-sign crop into a fixed-length numeric feature vector that a classifier can consume. Feature extraction is **composable**: a `FeatureConfig` can list `FeatureStep`s, each naming an extractor and the source image it should see (raw, masked, or canonical). `FeatureSet` resolves those steps lazily and concatenates the results in order.

All crops are expected to be **uint8, shape `(H, W, 3)`, BGR** (OpenCV channel order), as produced by the segmentation step. Canonical extractors may internally produce grayscale or binary images, but the public input contract stays BGR.

Feature extraction optionally accepts a `mask` (uint8, same spatial shape as the crop). When a mask is provided, **pixel-level extractors** (histogram) count only pixels where the mask is non-zero, and **gradient-based extractors** (HOG) zero out non-mask pixels before computing gradients. Passing `mask=None` (the default) preserves full-crop behaviour. Canonical sources use their own canonical masks and ignore a caller-provided mask.

## Folder structure

```
traffic-sign/feature_extraction/
├── __init__.py              # package marker (empty)
├── config.py                # CROP_SIZE and frozen config dataclasses
├── feature_set.py           # EXTRACTORS registry, ImageContext, FeatureSet
├── canonical.py             # canonical sign / inner / left-digit normalization
├── canonical_features.py    # reusable FeatureSet presets for pipeline.FEATURES
├── visualization.py         # dataset discovery and canonical-grid plotting
├── FEAT_README.md           # this file
├── implementations/
│   ├── __init__.py          # package marker (empty)
│   ├── histogram.py         # color histogram extractor
│   ├── hog.py               # HOG extractor
│   └── digit.py             # left-digit / inner-pictogram structural extractor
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

Configuration for the color histogram extractor.

| Field | Type | Default | Description |
|---|---|---|---|
| `color_space` | `str` | `"rgb"` | Color space to compute the histogram in: `"rgb"`, `"hsv"`, or `"lab"` |
| `bins` | `tuple[int, int, int]` | `(16, 16, 16)` | Number of bins per channel |
| `norm` | `str` | `"none"` | Normalization: `"l1"`, `"l2"`, or `"none"` |

Supports an optional mask; pixels where the mask is zero are excluded from each channel histogram.

### `HoGConfig`

Configuration for the HOG extractor.

| Field | Type | Default | Description |
|---|---|---|---|
| `orientations` | `int` | `9` | Number of gradient orientation bins |
| `pixels_per_cell` | `tuple[int, int]` | `(8, 8)` | Cell size in pixels |
| `cells_per_block` | `tuple[int, int]` | `(2, 2)` | Cells per normalization block |

Supports an optional mask; non-mask pixels are set to 0 before gradients are computed, so boundary gradients carry no sign signal.

### `DigitConfig`

Configuration for `implementations/digit.py`.

| Field | Type | Default | Description |
|---|---|---|---|
| `zoning_grids` | `tuple[int, ...]` | `(4, 6)` | Multi-scale zoning grids for the left digit |
| `profile_bins` | `int` | `16` | Bins used for horizontal and vertical projection profiles |
| `crossing_lines` | `int` | `6` | Number of evenly spaced rows and columns used for stroke-crossing counts |
| `inner_zoning_grid` | `int` | `4` | Coarse zoning grid for the optional inner-pictogram mask |

### `CanonicalConfig`

Configuration for `canonical.py`. Important defaults:

| Field | Default | Description |
|---|---|---|
| `sign_size` | `80` | Canonical sign side length |
| `inner_size` | `48` | Canonical inner-pictogram side length |
| `left_digit_size` | `32` | Canonical left-digit side length |
| `sign_padding` | `4` | Padding around the segmented sign |
| `inner_padding` | `3` | Padding around the inner pictogram |
| `digit_padding` | `0.12` | Relative padding around the cropped digit |

It also holds the Sauvola/Otsu binarization parameters, morphology settings, and digit-split settings.

### `MaskConfig`

Optional mask configuration. `apply=True` applies the provided mask; `source` can be `"auto"` or an upstream stage id. A `None` mask uses the full crop.

### `FeatureStep`

One extractor invocation in a composable feature pipeline.

| Field | Type | Default | Description |
|---|---|---|---|
| `extractor` | `str` | required | One of `"hist"`, `"hog"`, or `"digit"` |
| `source` | `str` | `"raw"` | One of `"raw"`, `"masked"`, `"canonical_sign"`, `"canonical_inner"`, `"canonical_digit"` |
| `config` | `Any` | `None` | Per-step config. If `None`, the matching field on `FeatureConfig` is used |
| `alias` | `str \| None` | `None` | Group name in `feature_groups`; defaults to `extractor` |

Example:

```python
from feature_extraction.config import FeatureConfig, FeatureStep, HoGConfig

cfg = FeatureConfig(steps=(
    FeatureStep(extractor="hist", source="raw"),
    FeatureStep(
        extractor="hog",
        source="canonical_inner",
        config=HoGConfig(pixels_per_cell=(4, 4)),
        alias="inner_hog",
    ),
    FeatureStep(extractor="digit", source="canonical_digit"),
))
```

`FeatureStep.from_dict(d)` reconstructs a nested `config` dict into `HistConfig`, `HoGConfig`, or `DigitConfig` based on `d["extractor"]`.

### `FeatureConfig`

Top-level configuration that selects which feature groups are active and holds their settings.

| Field | Type | Default | Description |
|---|---|---|---|
| `enabled` | `tuple[str, ...]` | `("hist", "hog")` | Extractors used when `steps is None`; order is the concatenation order |
| `hist` | `HistConfig` | `HistConfig()` | Settings for histogram steps without an explicit config |
| `hog` | `HoGConfig` | `HoGConfig()` | Settings for HOG steps without an explicit config |
| `canonical` | `CanonicalConfig` | `CanonicalConfig()` | Settings used by `ImageContext.canonical` |
| `mask` | `Optional[MaskConfig]` | `None` | Optional mask configuration |
| `digit` | `DigitConfig` | `DigitConfig()` | Settings for digit steps without an explicit config |
| `steps` | `tuple[FeatureStep, ...] \| None` | `None` | Explicit composable pipeline. `None` builds raw steps from `enabled` |

When `steps is None`, `FeatureSet` builds one `FeatureStep(extractor=name, source="raw")` per entry in `enabled`. With the default config this reproduces the original raw `hist` + `hog` behaviour exactly, with no segmentation overhead.

Helpers:

- `to_dict()` — returns the config as a nested plain `dict` (`dataclasses.asdict`).
- `from_dict(d)` — rebuilds a `FeatureConfig` from that `dict`, including `digit` and `steps`.

### `DEFAULT_CONFIG`

```python
DEFAULT_CONFIG = FeatureConfig()
```

With the defaults, the histogram uses RGB, `16` bins per channel, and no normalization, producing a **48-dimensional** histogram. The default HOG produces **8100** values, so the full default vector is **8148** values.

> Config objects are frozen, so create a new instance instead of mutating one:
> ```python
> from feature_extraction.config import FeatureConfig, HistConfig
>
> cfg = FeatureConfig(
>     enabled=("hist",),
>     hist=HistConfig(color_space="hsv", bins=(8, 8, 8), norm="l2"),
> )
> ```

## Feature Set

`feature_set.py` exposes the `EXTRACTORS` registry, the lazy `ImageContext`, and the `FeatureSet` class.

### `EXTRACTORS`

```python
EXTRACTORS: dict[str, Callable[[np.ndarray, Any, np.ndarray | None], np.ndarray]] = {
    "hist": hist_features,
    "hog": hog_features,
    "digit": digit_features,
}
```

Each entry maps a **feature name** to a function `extractor(crop, cfg, mask=None) -> 1D np.ndarray`. A name normally matches a field on `FeatureConfig` (for example, `"hist"` uses `config.hist`), unless the step supplies its own `config`.

### `ImageContext`

`ImageContext(raw_bgr, canonical_cfg)` wraps one image and lazily computes expensive canonical outputs.

| Member | Description |
|---|---|
| `seg` | Property. Runs `segment(preprocess(raw_bgr))` once on first access and caches the `SegResult`. |
| `canonical` | Property. Runs `normalize_sign(raw_bgr, seg, canonical_cfg)` once on first access and caches the `CanonicalResult`. |
| `resolve(source, override_mask=None)` | Returns `(crop, mask)` for one feature source. |

Source resolution:

| `source` | Crop | Mask |
|---|---|---|
| `"raw"` | `raw_bgr` | `override_mask` |
| `"masked"` | `raw_bgr` | `override_mask` if provided, otherwise `seg.G` |
| `"canonical_sign"` | `canonical.sign` | `canonical.sign_mask` |
| `"canonical_inner"` | `cv2.cvtColor(canonical.inner, cv2.COLOR_GRAY2BGR)` | `canonical.inner_mask` |
| `"canonical_digit"` | `canonical.left_digit` | `canonical.inner_binary` |

`"raw"` never touches `seg` or `canonical`, so raw-only pipelines pay no segmentation cost. Canonical sources share the same cached context, so segmentation and normalization run at most once per image.

### `FeatureSet`

`FeatureSet(config=DEFAULT_CONFIG)` validates the requested steps and measures each group's size once, so the object can be built once and reused for every image.

| Member | Description |
|---|---|
| `__init__(config)` | Resolves `config.steps` or builds raw steps from `config.enabled`. Raises `ValueError` for unknown extractors, invalid sources, duplicate group keys, or missing config fields. Measures group slices on a blank `ImageContext`. |
| `steps` | The resolved `tuple[FeatureStep, ...]` used by this feature set. |
| `__len__()` | Length of the full concatenated feature vector. |
| `extract_features(crop, mask=None)` | Validates the crop, creates one `ImageContext`, resolves each step, runs the extractor, concatenates, and returns a 1D `float32` vector. |
| `extract_features_batch(crops, masks=None)` | Runs `extract_features` over a sequence. `masks` may provide one mask (or `None`) per crop. Returns an `(N, len(self))` `float32` matrix. Returns an empty `(0, len(self))` array for no crops. |
| `feature_groups` | `dict[str, slice]` mapping each group key (`step.alias or step.extractor`) to its slice in the final vector. |

Validation rules:

- Every `extractor` must be in `EXTRACTORS`.
- Every `source` must be one of the five values above.
- Every group key (`alias or extractor`) must be unique. Use an alias when repeating an extractor.
- If `step.config is None`, the matching field on `FeatureConfig` must exist.

Usage with the default config:

```python
from feature_extraction.config import DEFAULT_CONFIG
from feature_extraction.feature_set import FeatureSet

feature_set = FeatureSet(DEFAULT_CONFIG)
print(len(feature_set))              # 8148 with default hist + hog
print(feature_set.feature_groups)    # {'hist': slice(0, 48), 'hog': slice(48, 8148)}

vec = feature_set.extract_features(crop_bgr)          # (8148,) float32
vec_masked = feature_set.extract_features(crop_bgr, mask=seg.G)
batch = feature_set.extract_features_batch(crops)     # (N, 8148) float32
batch_masked = feature_set.extract_features_batch(crops, masks=[None, mask_b])
```

Usage with explicit steps:

```python
from feature_extraction.config import FeatureConfig, FeatureStep, HoGConfig
from feature_extraction.feature_set import FeatureSet

feature_set = FeatureSet(FeatureConfig(steps=(
    FeatureStep(
        extractor="hog",
        source="canonical_inner",
        config=HoGConfig(pixels_per_cell=(4, 4)),
        alias="inner_hog",
    ),
    FeatureStep(extractor="digit", source="canonical_digit"),
)))

print(feature_set.feature_groups)
# {'inner_hog': slice(0, 4356), 'digit': slice(4356, 4475)}
```

Crop validation (`_check_crop`) rejects anything that is not `uint8` with shape `(H, W, 3)` and raises `ValueError`.

## Implementations

Feature extractors live in `implementations/`. Each file is a standalone function, which keeps them easy to test and reuse independently of `FeatureSet`.

### `implementations/histogram.py` — `hist_features(crop, cfg, mask=None)`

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

### `implementations/hog.py` — `hog_features(crop, cfg, mask=None)`

Converts the BGR crop to grayscale, optionally zeros non-mask pixels, and computes `skimage.feature.hog` with `block_norm="L2-Hys"` and `feature_vector=True`. Returns a 1D vector of HOG features.

`hog_features_with_visualization(crop, cfg, mask=None)` returns `(features, visualization)`.

With the default `HoGConfig` on a `128x128` crop this produces **8100** values.

### `implementations/digit.py` — `digit_features(crop, cfg, mask=None)`

Structural features for the canonical left digit and optional inner pictogram.

- `crop` is `canonical.left_digit` (`32x32` uint8 binary). A 3-channel image is accepted and converted to grayscale before binarization.
- `mask` is optional `canonical.inner_binary` (`48x48` uint8 binary).

On the digit crop:

- Multi-scale zoning ink fractions for each grid in `cfg.zoning_grids` (`4x4` and `6x6` by default).
- Normalized horizontal and vertical projection profiles resampled to `cfg.profile_bins`.
- Stroke-crossing counts (`0 -> 1`) along `cfg.crossing_lines` rows and columns.
- Bounding-box aspect ratio, solidity, Euler number, and normalized ink centroid.

On the inner mask, when provided:

- Coarse `cfg.inner_zoning_grid` zoning ink fractions.
- Total ink fraction.
- Connected-component count.

Default output lengths are **101** without a mask and **119** with `inner_binary`.

### `canonical.py`

Builds deterministic canonical representations from one `raw_bgr` and its `SegResult`:

- `canonical_sign(...)` → canonical BGR sign, sign mask, optional triangle affine.
- `canonical_inner(...)` → canonical inner grayscale patch and inner mask.
- `isolate_left_digit(...)` → left-digit crop using `_binarize_inner` and `_split_left_digit`.
- `normalize_sign(...)` → all canonical outputs as a `CanonicalResult`.
- `normalize_sign_safe(...)` → same, with a deterministic zero-array fallback on errors.

`CanonicalResult` fields:

| Field | Shape | Description |
|---|---|---|
| `sign` | `(80, 80, 3)` | Canonical BGR sign |
| `sign_mask` | `(80, 80)` | Canonical sign mask |
| `inner` | `(48, 48)` | Canonical inner grayscale patch |
| `inner_mask` | `(48, 48)` | Canonical inner mask |
| `inner_binary` | `(48, 48)` | Binary ink inside the canonical inner patch |
| `left_digit` | `(32, 32)` | Binary left-digit crop |
| `affine` | `(2, 3) \| None` | Triangle affine transform when applicable |

`normalize_sign` computes `inner_binary` once and derives `left_digit` from it. `isolate_left_digit` remains available for backward compatibility.

### `visualization.py`

Helpers for inspecting canonical crops:

- `discover_dataset_samples(root, per_class=3)` — deterministic sample discovery across classes.
- `prepare_canonical_sample(image, cfg)` — runs `segment` and `normalize_sign`.
- `overlay_original(image, seg_result)` — overlays the `G` contour and triangle vertices.
- `plot_canonical_grid(records, cfg, max_images=12)` — builds a matplotlib figure with the original, canonical sign, canonical inner, and left digit.

### `canonical_features.py`

Reusable `FeatureSet` presets, built once at module import:

| Function | Steps | Default length |
|---|---|---|
| `hog_hist_masked(bgr)` | masked `hist` + masked `hog` | `8148` |
| `canonical_only(bgr)` | canonical inner `hog` (`4x4` cells) + canonical `digit` | `4475` |
| `hog_hist_canonical(bgr)` | **original image**: raw `hist` + raw `hog` + canonical inner `hog` (`4x4` cells) + canonical `digit` | `12623` |
| `cropped_hog_hist_canonical(bgr)` | **cropped image**: canonical sign `hist` + `hog` + canonical inner `hog` (`4x4` cells) + canonical `digit` | `7439` |
| `masked_hog_hist_canonical(bgr)` | **masked original image**: masked `hist` + masked `hog` + canonical inner `hog` (`4x4` cells) + canonical `digit` | `12623` |

Each function returns a 1D `float32` vector. Blank images and extraction exceptions return a deterministic all-zero vector of the same length.

## Pipeline presets

`pipeline.FEATURES` exposes:

| Key | Function |
|---|---|
| `"dummy"` | `dummy_features` |
| `"hog_hist"` | `hog_hist` |
| `"hog_hist_masked"` | `hog_hist_masked` |
| `"canonical_only"` | `canonical_only` |
| `"hog_hist_canonical"` | `hog_hist_canonical` |
| `"cropped_hog_hist_canonical"` | `cropped_hog_hist_canonical` |
| `"masked_hog_hist_canonical"` | `masked_hog_hist_canonical` |

`"dummy"` and `"hog_hist"` are intentionally unchanged so existing `.cache/` entries remain valid. `DEFAULT_FEATURE` remains `"hog_hist"`.

## Tests

Deterministic smoke tests live in `tests/test_feature_pipeline.py`:

```bash
python tests/test_feature_pipeline.py
```

They cover output shapes and dtypes, determinism, lazy raw extraction, `ImageContext` source resolution and caching, batch masks, preset registration, and zero-vector fallbacks.

## Notebooks

The `notebooks/` folder is for **testing how the implementations work** — exploration and sanity checks, not production code.
