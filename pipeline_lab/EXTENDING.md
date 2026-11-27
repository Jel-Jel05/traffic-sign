# Extending the Traffic Sign Processing Lab

This document is the developer reference for `traffic_sign/pipeline_lab/`. It explains
how the lab is put together and gives step-by-step recipes for adding:

1. [Preprocessing operations](#5-extending-preprocessing)
2. [Segmentation operations](#6-extending-segmentation)
3. [Feature-extraction families](#7-extending-feature-extraction)
4. [Model inference and the image / predicted / correct-label UI](#8-model-inference-inference-only)

The lab is an **orchestration layer**. It does not reimplement image processing.
Every stage calls the project's real implementations in:

```text
traffic_sign/preprocessing/preprocess.py
traffic_sign/segmentation/segment.py
traffic_sign/feature_extraction/
```

---

## 1. Purpose and scope

### What the lab is for

- Experimenting with preprocessing, segmentation, and feature extraction on a
  chosen subset of a local dataset.
- Seeing every intermediate artifact, parameter, metric, and error.
- Saving reproducible experiment manifests and comparing stored runs.

### What this version does not do

- It does not train models.
- It does not compute accuracy, F1, confusion matrices, or cross-validation.
- It does not run batch evaluation.
- Model **inference** is supported in the design below, but the model source is
  still to be decided.

Those exclusions are intentional. Section 8 documents where they would go if
they are added later.

### Design rules

- **No algorithm code in the lab.** `engine.py` only resolves inputs, calls
  project functions, saves artifacts, and records what happened.
- **The catalog is the contract.** The frontend builds its operation list from
  `GET /api/catalog`. If an operation is not in the catalog, the UI cannot use it.
- **Pipelines are linear.** Each stage consumes one upstream artifact.
- **Every stage receives a copy.** The original image is stored once and never
  modified.
- **Failures are isolated per stage.** A failed stage is recorded with a
  message, details, and suggestion; later stages can still run if they have a
  compatible input.

---

## 2. Architecture at a glance

### File map

| File | Role |
|---|---|
| `pipeline_lab/app.py` | Flask routes, error handlers, CLI entry point |
| `pipeline_lab/engine.py` | Catalog, validation, port resolution, execution, artifacts, manifests, history |
| `pipeline_lab/dataset.py` | Folder indexing, class inference, thumbnails, safe path resolution |
| `pipeline_lab/index.html` | App shell and page containers |
| `pipeline_lab/static/js/main.js` | Router and sidebar |
| `pipeline_lab/static/js/state.js` | App state, persistence, catalog model, design-time port resolution |
| `pipeline_lab/static/js/setup.js` | Dataset folder and image selection |
| `pipeline_lab/static/js/design.js` | Catalog, pipeline builder, flow strip |
| `pipeline_lab/static/js/run.js` | Batch execution over the selected subset |
| `pipeline_lab/static/js/results.js` | Shared result/detail renderer for Run and History |
| `pipeline_lab/static/js/history.js` | Stored experiments and A/B comparison |
| `pipeline_lab/static/js/charts.js` | Canvas charts (ring, histogram, sparkline) |
| `pipeline_lab/static/js/ui.js` | DOM, formatting, toast, modal, badge helpers |
| `pipeline_lab/static/css/style.css` | Complete design system |


`index.html` loads `static/js/main.js`. `app.js` is not imported anywhere.

### Request flow

```text
Browser
  └─ POST /api/run-dataset { root, rel, pipeline, batch }
       └─ app.run_dataset()
            ├─ dataset.resolve_image(root, rel)
            ├─ dataset.classify_rel(rel)          → class_id / class_name
            └─ engine.run_experiment(bytes, rel, pipeline, source_meta, batch)
                 ├─ _validate_upload / _decode_image
                 ├─ _normalise_stages(pipeline)
                 ├─ for each stage:
                 │    ├─ _resolve_input(...)       → Artifact + port
                 │    ├─ _execute_operation(...)   → Artifact + payload
                 │    └─ record status / metrics / outputs / errors
                 └─ write outputs/<exp_id>/manifest.json
```

### Execution model

- `run_experiment()` creates `outputs/.tmp-<exp_id>/`, writes everything there,
  then atomically renames it to `outputs/<exp_id>/`.
- Each stage gets a filename prefix `stage_NN`.
- A stage's `Artifact` is appended to a list only if the stage succeeds.
- `input="auto"` scans backwards through the successful artifacts and picks the
  nearest one with a compatible port.
- `input="original"` always uses the untouched image.
- `input="<stage_id>"` uses an explicit earlier stage; it must have succeeded.
- Disabled stages are skipped and never become input candidates.

### The three categories that exist today

```text
preprocessing  → image
segmentation   → segresult / mask / points / model / maps / image / colormaps
feature        → features
```

The model-inference design in section 8 adds a fourth category,
`classification`, without changing the existing three.

---

## 3. Running and smoke-testing

### Start the lab

```bash
python pipeline_lab/app.py --debug
# or
python pipeline_lab/app.py --port 5050 --open
```

Default URL: `http://127.0.0.1:5000/`

### Smoke tests

```bash
# Catalog loads and contains the expected groups
curl -s http://127.0.0.1:5000/api/catalog | python -m json.tool

# Dataset index works for a folder
curl -s "http://127.0.0.1:5000/api/dataset?root=/path/to/Training%20Set" \
  | python -m json.tool

# One image, one stage
curl -s -X POST http://127.0.0.1:5000/api/run-dataset \
  -H 'Content-Type: application/json' \
  -d '{
    "root": "/path/to/Training Set",
    "rel": "0/00000_00000_00000.png",
    "pipeline": [
      {"id": "s1", "operation": "preprocess:none", "enabled": true, "input": "original", "params": {"size": 128}}
    ]
  }' | python -m json.tool
```

Check that:

- The response contains `experiment.stages[0].status == "success"`.
- `outputs/<exp_id>/manifest.json` exists.
- `outputs/<exp_id>/stage_01_out.png` exists.
- The Run page shows the experiment and the History page lists it.

### Useful endpoints while developing

```text
GET  /api/catalog
GET  /api/health
GET  /api/config
GET  /api/dataset?root=...
GET  /api/dataset/meta?root=...&rel=...
GET  /api/dataset/thumb?root=...&rel=...&size=220
POST /api/run-dataset
POST /api/run
GET  /api/experiments
GET  /api/experiments/<id>
DEL  /api/experiments/<id>
DEL  /api/experiments
GET  /outputs/<id>/<file>
```

---

## 4. Core contracts

### 4.1 Operation descriptor

Every catalog entry is a dictionary with this shape:

```python
{
    "id": "preprocess:clahe",              # unique; pipeline stages reference this
    "category": "preprocessing",           # preprocessing | segmentation | feature
    "operation": "clahe",                  # implementation-level method name
    "name": 'preprocess(method="clahe")',  # shown in the catalog
    "short_name": "CLAHE",                 # shown in stage cards and flow strip
    "function": "traffic_sign.preprocessing.preprocess.preprocess",
    "description": "...",                  # catalog help text
    "params": [SIZE_PARAM],                # parameter schema, see 4.2
    "accepts": [
        {"port": "image", "label": "BGR uint8 image (H x W x 3)"}
    ],
    "produces": "image",                   # single primary output port
    "provides": ["image"],                 # every port this stage exposes
    "note": "...",                         # optional UI note
}
```

Optional fields used by specific categories:

| Field | Used by | Meaning |
|---|---|---|
| `treatment` | preprocessing | Informational: `True` if the method alters pixels |
| `kind` | segmentation | `"complete"` or `"diagnostic"` |
| `families` | feature | Feature-family descriptors |
| `supports_masks` | feature | Documents that masked extraction is supported |

`OP_INDEX` is built in `engine.py`:

```python
OP_INDEX = {
    op["id"]: op for op in [*PREPROCESSING, *SEGMENTATION, FEATURE_OP]
}
```

**Any new operation must end up in `OP_INDEX`**, or `_normalise_stages()` raises
`Unknown operation ...`.

### 4.2 Parameter schema

`_validate_params()` supports exactly five parameter types:

| `type` | Value | Extra keys |
|---|---|---|
| `int` | integer | `min`, `max`, `step`, `help` |
| `float` | finite number | `min`, `max`, `step`, `help` |
| `select` | one of `choices` | `choices`, `help` |
| `bool` | `true` / `false` | `help` |
| `int_tuple` | list of N integers | `length`, `min`, `max`, `help` |

Example:

```python
_param(
    "tol",
    "Inlier tolerance (px)",
    "float",
    2.0,
    min=0.1,
    max=20.0,
    step=0.1,
    help="fit_circle(tol=...)",
)
```

The frontend mirrors this in `design.js`:

- `parseParamValue(spec, raw)` validates input.
- `buildParam(spec, values, onChange)` renders the control.
- `buildParamsGrid(schema, values, onChange)` renders a grid.

If you add a new parameter type, update **both** `_validate_params()` in
`engine.py` and `parseParamValue()` / `buildParam()` in `design.js`.

### 4.3 Ports and artifacts

Current port names:

```text
image       BGR uint8 image
segresult   structured segmentation result
colormaps   red/blue chromaticity maps
mask        binary mask
points      boundary points
model       geometry model (circle/triangle)
maps        float maps
features    feature vector
```

`Artifact` is defined in `engine.py`:

```python
@dataclass
class Artifact:
    stage_id: str
    label: str
    kind: str
    data: Any
    ports: list[str]
    primary_url: str | None = None
    note: str | None = None
```

`_port_data()` only special-cases `kind == "segresult"`:

| Requested port | Returned value |
|---|---|
| `segresult` | the `SegResult` object |
| `image` | `result.img` |
| `model` | `result.model` |
| `mask` | `result.G` |

For every other artifact kind, `_port_data()` returns `artifact.data`.

### 4.4 Stage payload

A normal stage:

```json
{
  "id": "stage-abc123",
  "operation": "segment",
  "enabled": true,
  "input": "auto",
  "params": {}
}
```

A feature stage uses `families` instead of `params`:

```json
{
  "id": "stage-def456",
  "operation": "features",
  "enabled": true,
  "input": "auto",
  "families": [
    {
      "id": "hist",
      "params": {"color_space": "rgb", "bins": [16, 16, 16], "norm": "none"}
    },
    {
      "id": "hog",
      "params": {"orientations": 9, "pixels_per_cell": [8, 8], "cells_per_block": [2, 2]}
    }
  ]
}
```

Validation rules in `_normalise_stages()`:

- Pipeline must be a list.
- Maximum `MAX_STAGES = 60`.
- Each stage id must match `^[A-Za-z0-9_-]{1,80}$` and be unique.
- `enabled` must be a boolean.
- `input` is `"auto"`, `"original"`, or an earlier stage id.
- Feature stages need at least one enabled family.
- Unknown families and duplicate families are rejected.

### 4.5 Manifest

`run_experiment()` returns and stores a manifest with:

```json
{
  "id": "20261121T101500-abc12345",
  "created_at": "2026-11-21T10:15:00.000+00:00",
  "finished_at": "2026-11-21T10:15:00.420+00:00",
  "filename": "0/00000_00000_00000.png",
  "dataset": {
    "root": "/path/to/Training Set",
    "rel": "0/00000_00000_00000.png",
    "name": "00000_00000_00000.png",
    "class_id": 0,
    "class_name": "Speed Limit 20"
  },
  "batch": {"id": "batch-...", "index": 1, "total": 10, "label": "selected subset"},
  "source": {"width": 1360, "height": 1024, "channels": 3, "dtype": "uint8"},
  "original": {"url": "/outputs/<id>/original.png", "width": 1360, "height": 1024},
  "stages": [],
  "execution_order": [],
  "summary": {},
  "notes": [],
  "final": {"url": "...", "label": "...", "stage_id": "...", "order": 1, "kind": "preprocessing"}
}
```

Per-stage record fields:

```text
stage_id, order, category, operation, label, short_name, enabled,
params, input, status, duration_ms, images, primary, outputs,
metrics, segmentation, feature, notes, error, exec_order
```

`status` is one of `pending`, `success`, `error`, `disabled`.

`final` is selected by scanning stages in reverse and taking the last
successful stage that has a `primary` URL. If no stage has one, `final` is the
original image.

### 4.6 Outputs directory

```text
outputs/
  20261121T101500-abc12345/
    original.png
    manifest.json
    stage_01_out.png
    stage_02_overlay.png
    stage_02_img.png
    stage_02_G.png
    stage_02_inner.png
    stage_02_V.png
    stage_02_gray_norm.png
    stage_02_ring_vis.json
    stage_02_model.json
    stage_03_features.json
    stage_03_features.csv
    stage_03_hist.json
    stage_03_hog_vis.png
```

Naming helpers:

- `_save_bgr(outdir, exp_id, name, image, images, label, key=..., kind=...)`
- `_save_mask(...)`
- `_save_float_map(...)`
- `_save_colormap(...)`
- `_write_json(...)`
- `_write_vector_csv(...)`

All saved images are PNG. `_url(exp_id, filename)` builds
`/outputs/<exp_id>/<filename>`.

---

## 5. Extending preprocessing

There are two ways to add a preprocessing step.

### 5.1 Case A — a new method inside the existing `preprocess()`

This is the common case. `preprocess()` already has a `method` argument, and the
engine calls it for every `preprocessing` stage:

```python
preprocess(np.array(data, copy=True), size=size, method=method)
```

#### Step 1: add the method to `preprocess.py`

`traffic_sign/preprocessing/preprocess.py`:

```python
# 1. Extend the allowed method tuple.
if method not in (
    "none", "clahe", "white_balance", "median", "exposure_gamma",
    "local_gain", "bilateral", "salt_pepper", "median_native",
    "my_filter",                       # ← new
):
    raise ValueError(f"Unknown preprocessing method: {method!r}")

# 2. Implement it.
#    - before resize if it must see native pixels
#    - after resize if it operates on the working crop
if method == "my_filter":
    # img_bgr is uint8 HxWx3 BGR
    out = cv2.GaussianBlur(out, (3, 3), 0)
```

Rules:

- Input/output must be a non-empty `uint8` `HxWx3` BGR image.
- Do not modify the caller's array; `preprocess()` works on a copy.
- `size` is validated by the caller and by `preprocess()`.
- `salt_pepper` and `median_native` run **before** resize.
- Every other method runs **after** resize.

#### Step 2: add a catalog entry

`pipeline_lab/engine.py`, in `PREPROCESSING_OPS`:

```python
{
    "method": "my_filter",
    "name": "My filter",
    "description": "3x3 Gaussian blur applied after resize.",
    "treatment": True,
},
```

That is all. `PREPROCESSING` is generated from this list, so the catalog, the
design page, parameter validation, and execution all pick it up automatically.

#### Step 3: smoke-test

```bash
curl -s -X POST http://127.0.0.1:5000/api/run-dataset \
  -H 'Content-Type: application/json' \
  -d '{
    "root": "/path/to/Training Set",
    "rel": "0/00000_00000_00000.png",
    "pipeline": [
      {"id": "s1", "operation": "preprocess:my_filter", "enabled": true,
       "input": "original", "params": {"size": 128}}
    ]
  }'
```

### 5.2 Case B — a standalone preprocessing function

Use this when the function has a different signature or needs its own artifact
type.

#### Step 1: add the operation descriptor directly to `PREPROCESSING`

```python
PREPROCESSING.append({
    "id": "preprocess:my_standalone",
    "category": "preprocessing",
    "operation": "my_standalone",
    "name": "my_standalone()",
    "short_name": "My standalone step",
    "function": "traffic_sign.preprocessing.my_module.my_standalone",
    "description": "...",
    "params": [
        _param("strength", "Strength", "float", 1.0, min=0.0, max=4.0, step=0.1),
    ],
    "accepts": [{"port": "image", "label": "BGR uint8 image"}],
    "produces": "image",
    "provides": ["image"],
})
```

#### Step 2: add a dispatch branch

In `_execute_operation()`, place the explicit branch **before** the generic
`if op["category"] == "preprocessing"` branch:

```python
if op["id"] == "preprocess:my_standalone":
    from traffic_sign.preprocessing.my_module import my_standalone
    result = my_standalone(
        np.array(data, copy=True),
        strength=float(stage["params"]["strength"]),
    )
    primary_url = _save_bgr(
        outdir, exp_id, f"{prefix}_out", result, images,
        "my_standalone() output", key="output", kind="image",
    )
    metrics = {
        "strength": float(stage["params"]["strength"]),
        "shape": list(result.shape),
        "dtype": str(result.dtype),
    }
    artifact = Artifact(
        stage_id=stage["id"],
        label=stage["label"],
        kind="image",
        data=result,
        ports=["image"],
        primary_url=primary_url,
    )
elif op["category"] == "preprocessing":
    # existing generic branch
    ...
```

Return the standard payload from `_execute_operation()`:

```python
return artifact, {
    "images": images,
    "metrics": metrics,
    "notes": notes,
    "segmentation": None,
    "feature": None,
    "primary": primary_url,
    "outputs": _artifact_outputs(artifact, metrics=metrics),
}
```

### 5.3 Built-in full pipeline: `preprocess_pipeline()`

The catalog already exposes the team's combined preprocessing function as:

```text
id: preprocess:pipeline
function: traffic_sign.preprocessing.preprocess_pipeline.preprocess_pipeline
```

It is a standalone Case B operation because it has its own signature and runs
several steps in a fixed order: overlay removal at native resolution, resize,
LAB-L CLAHE, then bilateral filtering. Its parameters are:

| Parameter | Type | Meaning |
|---|---|---|
| `size` | `int` | Square output size forwarded to `preprocess_pipeline(size=...)` |
| `clean_overlays` | `bool` | Forwarded as `clean_overlays=...`; toggles white-circle and black-spot removal |

The engine calls the real function directly:

```python
result = preprocess_pipeline(
    np.array(data, copy=True),
    size=size,
    clean_overlays=clean_overlays,
)
```

Use `preprocess:pipeline` when you want the recommended end-to-end
preprocessing.

### 5.4 Preprocessing checklist

- [ ] Implementation added to `traffic_sign/preprocessing/preprocess.py` or a new module.
- [ ] Method name accepted by `preprocess()` **or** a new descriptor added to `PREPROCESSING`.
- [ ] Descriptor added to `PREPROCESSING_OPS` (Case A) or `PREPROCESSING` (Case B).
- [ ] Parameter schema uses a supported type.
- [ ] Output is saved with `_save_bgr` and assigned to `primary_url`.
- [ ] `Artifact.ports` includes `"image"`.
- [ ] Smoke test returns `status: "success"`.

---

## 6. Extending segmentation

Segmentation operations are explicit branches in `_execute_operation()`. The
catalog entry declares the ports; the branch performs the work.

### 6.1 Worked example: `threshold_segment`

#### Step 1: descriptor

Add to `SEGMENTATION` in `engine.py`:

```python
{
    "id": "threshold_segment",
    "category": "segmentation",
    "operation": "threshold_segment",
    "kind": "diagnostic",
    "name": "threshold_segment()",
    "short_name": "Grayscale threshold",
    "function": "traffic_sign.segmentation.segment.threshold_segment",
    "description": "Simple grayscale threshold, useful as a baseline mask.",
    "params": [
        _param(
            "threshold",
            "Threshold",
            "int",
            128,
            min=0,
            max=255,
            step=1,
            help="Pixels >= threshold become the mask.",
        )
    ],
    "accepts": [
        {"port": "image", "label": "BGR uint8 image"},
        {"port": "segresult", "label": "SegResult (uses .img)"},
    ],
    "produces": "mask",
    "provides": ["mask"],
}
```

#### Step 2: execution branch

Add before the `feature` branch in `_execute_operation()`:

```python
elif op["id"] == "threshold_segment":
    gray = cv2.cvtColor(np.asarray(data), cv2.COLOR_BGR2GRAY)
    threshold = int(stage["params"]["threshold"])
    mask = (gray >= threshold).astype(np.uint8)
    primary_url = _save_mask(
        outdir, exp_id, f"{prefix}_mask", mask, images,
        f"threshold_segment({threshold})", key="mask",
    )
    metrics = {
        "threshold": threshold,
        "area_fraction": float(mask.mean()) if mask.size else 0.0,
        "pixels": int(mask.sum()),
    }
    notes.append(
        "This is a diagnostic mask. It is not the same as segment()'s "
        "geometry-aware G mask."
    )
    artifact = Artifact(
        stage_id=stage["id"],
        label=stage["label"],
        kind="mask",
        data=mask,
        ports=["mask"],
        primary_url=primary_url,
    )
```

#### Step 3: port registration

If you reuse `mask`, nothing else is needed. If you introduce a new port, update
all four places:

```text
engine.py        PORT_LABELS
state.js         PORT_LABELS
ui.js            portLabel()
design.js        PORT_CLASS
```

### 6.2 Returning structured results

If the new operation returns an object rather than a plain array, decide how it
should be consumed:

- Use `kind="segresult"` only if the object has `img`, `G`, and `model` fields,
  because `_port_data()` assumes those.
- Otherwise use a new `kind` and return the object directly from `_port_data()`.
- Add a preview branch to `_artifact_outputs()` so the UI shows useful images.

`_artifact_outputs()` currently special-cases:

```text
segresult   overlay, img, G, model, inner, V, gray_norm
colormaps   red_url, blue_url
features    vector JSON, CSV, family visualisations
model       model JSON
```

### 6.3 Segmentation checklist

- [ ] Descriptor added to `SEGMENTATION`.
- [ ] `id` is unique and appears in `OP_INDEX`.
- [ ] `accepts` lists every compatible port.
- [ ] `produces` is the primary port; `provides` lists all ports.
- [ ] Branch added to `_execute_operation()`.
- [ ] Mask/map/overlay saved with the correct helper.
- [ ] `primary_url` points to a useful preview.
- [ ] `metrics` and `notes` explain what happened.
- [ ] New port registered in backend and frontend label maps.
- [ ] `None` / empty results are handled without crashing downstream stages.
- [ ] Smoke test returns `status: "success"`.

### 6.4 Segmentation invariants

- `segment()` works at fixed `S = 128`, takes no arguments, and returns a
  `SegResult` or a fallback `SegResult`.
- `SegResult.G` is the full geometric mask; `inner` is the ring-removed interior;
  `V` is the validity map; `gray_norm` is the local-contrast map.
- `fit_circle()` and `fit_triangle()` can return `None`.
- `render_G()` cannot run from a `None` model.
- `ring_validity()` and `local_norm()` require a `SegResult`, not a raw mask.
- `_cmask_for_result()` re-derives the colour mask with
  `color_maps()` + `binarize()`.
- Masks must be 2D and match the crop shape expected by downstream code.

---

## 7. Extending feature extraction

Feature extraction has five registration points. Miss one and the family will
either not appear, not validate, or not produce a correct vector slice.

### 7.1 The five registration points

| # | File | What to add |
|---|---|---|
| 1 | `feature_extraction/implementations/<name>.py` | Extractor function |
| 2 | `feature_extraction/config.py` | Config dataclass + `FeatureConfig` field |
| 3 | `feature_extraction/feature_set.py` | `EXTRACTORS` entry |
| 4 | `pipeline_lab/engine.py` | `FEATURE_FAMILIES` entry |
| 5 | `pipeline_lab/engine.py` | Config construction in `_execute_features()` |

### 7.2 Extractor contract

```python
def my_features(
    crop: np.ndarray,              # uint8 (H, W, 3) BGR
    cfg: MyFeatureConfig,
    mask: np.ndarray | None = None # uint8 (H, W), non-zero = include
) -> np.ndarray:                   # 1D float32
    ...
```

Rules:

- Return a **1D `float32`** vector.
- Accept a mask or explicitly document that it ignores it.
- Work on a blank `128x128` crop; `FeatureSet` measures slices this way.
- Do not mutate `crop`.

### 7.3 Worked example: an LBP-style family

#### Step 1: implementation

`traffic_sign/feature_extraction/implementations/lbp.py`:

```python
import numpy as np
import cv2


def lbp_features(crop, cfg, mask=None):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if mask is not None:
        mask = np.asarray(mask)
        if mask.shape != gray.shape:
            raise ValueError(
                f"Mask shape {mask.shape} does not match crop shape {gray.shape}."
            )
        include = mask != 0
    else:
        include = np.ones(gray.shape, dtype=bool)

    # Toy example: local gradient magnitude histogram.
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    magnitude = np.hypot(gx, gy)[include]
    hist, _ = np.histogram(magnitude, bins=cfg.bins, range=(0, 512))
    vector = hist.astype(np.float32)
    if cfg.norm == "l1":
        vector /= vector.sum() + 1e-6
    elif cfg.norm == "l2":
        vector /= np.sqrt((vector ** 2).sum()) + 1e-6
    return vector
```

#### Step 2: config

`traffic_sign/feature_extraction/config.py`:

```python
@dataclass(frozen=True)
class LBPConfig:
    bins: int = 16
    norm: str = "l2"  # "none" | "l1" | "l2"


@dataclass(frozen=True)
class FeatureConfig:
    enabled: tuple[str, ...] = ("hist", "hog")
    hist: HistConfig = field(default_factory=HistConfig)
    hog: HoGConfig = field(default_factory=HoGConfig)
    lbp: LBPConfig = field(default_factory=LBPConfig)   # ← new
    mask: Optional[MaskConfig] = None
```

The field name must match the `EXTRACTORS` key.

#### Step 3: registry

`traffic_sign/feature_extraction/feature_set.py`:

```python
from traffic_sign.feature_extraction.implementations.lbp import lbp_features

EXTRACTORS = {
    "hist": hist_features,
    "hog": hog_features,
    "lbp": lbp_features,       # ← new
}
```

`FeatureSet` calls:

```python
EXTRACTORS[name](crop, getattr(self.config, name), mask=mask)
```

So the key and the `FeatureConfig` field must match exactly.

#### Step 4: catalog entry

`pipeline_lab/engine.py`, in `FEATURE_FAMILIES`:

```python
{
    "id": "lbp",
    "name": "LBP gradient histogram",
    "function": "traffic_sign.feature_extraction.implementations.lbp.lbp_features",
    "description": "Histogram of local gradient magnitudes.",
    "default_enabled": False,
    "params": [
        _param("bins", "Bins", "int", 16, min=2, max=256, step=1),
        _param(
            "norm",
            "Normalisation",
            "select",
            "l2",
            choices=["none", "l1", "l2"],
        ),
    ],
},
```

Set `default_enabled: False` for expensive or experimental families.

#### Step 5: config construction

`_execute_features()` currently builds only `HistConfig` and `HoGConfig`:

```python
hist_cfg = HistConfig(...)
hog_cfg = HoGConfig(...)
config = FeatureConfig(
    enabled=tuple(family["id"] for family in families),
    hist=hist_cfg,
    hog=hog_cfg,
    mask=mask,
)
```

Add the new config:

```python
lbp_cfg = LBPConfig(
    bins=int(family_params.get("lbp", {}).get("bins", 16)),
    norm=family_params.get("lbp", {}).get("norm", "l2"),
)
config = FeatureConfig(
    enabled=tuple(family["id"] for family in families),
    hist=hist_cfg,
    hog=hog_cfg,
    lbp=lbp_cfg,
    mask=mask,
)
```

If you skip this step, the family is enabled but its parameters are ignored, and
`FeatureConfig` uses defaults.

#### Step 6 (optional): visualisation

The family report loop in `_execute_features()` currently handles `hist` and
`hog`. Add a branch if a visualisation is useful:

```python
elif fid == "lbp":
    try:
        # Build a small image or chart data and save it.
        report["viz"] = {
            "type": "image",
            "url": _save_bgr(...),
            "label": "LBP visualisation",
        }
    except Exception as exc:
        report["viz_error"] = f"{type(exc).__name__}: {exc}"
```

For a chart instead of an image, use `"type": "hist"` and add a renderer in
`results.js` / `charts.js`.

### 7.4 Feature checklist

- [ ] Extractor returns 1D `float32`.
- [ ] Extractor works on a blank `128x128` crop.
- [ ] Mask handling is correct or explicitly unsupported.
- [ ] Config dataclass added.
- [ ] `FeatureConfig` field added with a default.
- [ ] `EXTRACTORS` key matches the config field name.
- [ ] `FEATURE_FAMILIES` entry added.
- [ ] `_execute_features()` constructs the config and passes it.
- [ ] Optional visualisation added.
- [ ] Vector length and slice appear correctly in the Feature Explorer.
- [ ] Smoke test shows the family in the stage report.

### 7.5 Feature gotchas

- `FeatureSet` measures vector slices by running each extractor on a blank crop.
  A new extractor must not fail on all-zero input.
- `FeatureSet` requires `uint8` BGR `(128, 128, 3)`.
- `config.mask` is not used by `FeatureSet`; the `mask=` argument is.
  `_execute_features()` currently passes the ndarray into `FeatureConfig.mask`
  too, which is type-inconsistent but harmless.
- Family order is concatenation order.
- `hist` bins must have length 3.
- HOG cells must fit the 128×128 crop.
- The feature artifact's `data` does **not** contain the full vector today; it
  contains statistics and a sampled preview. Section 8.4 explains what to change
  if a model consumes features.

---

## 8. Model inference (inference only)

### 8.1 Scope

This version supports **one image → one predicted label**. It deliberately does
not include:

- accuracy, weighted F1, precision, recall, or confusion matrices;
- batch evaluation over a dataset;
- cross-validation or `folds.json` splitting;
- training.

The UI shows the image, the predicted label, and the correct label. That is the
entire evaluation surface.

### 8.2 New category and operation

Add a `classification` category so it does not collide with the existing
geometry `model` port.

Recommended catalog shape:

```python
CLASSIFICATION = [
    {
        "id": "model:predict",
        "category": "classification",
        "operation": "predict",
        "name": "Model prediction",
        "short_name": "Predict",
        "function": "pipeline_lab.models.ModelAdapter.predict",
        "description": "Run the registered model on the resolved input.",
        "params": [
            # A model selector is added dynamically in get_catalog().
        ],
        "accepts": [
            {"port": "features", "label": "feature vector"},
            # or {"port": "image", "label": "BGR uint8 image"} depending on the adapter
        ],
        "produces": "prediction",
        "provides": ["prediction"],
    }
]
```

Port label:

```python
PORT_LABELS = {
    ...
    "prediction": "prediction",
}
```

Add `CLASSIFICATION` to `OP_INDEX` and to `get_catalog()`:

```python
OP_INDEX = {
    op["id"]: op for op in [*PREPROCESSING, *SEGMENTATION, *CLASSIFICATION, FEATURE_OP]
}
```

```python
def get_catalog():
    return {
        ...
        "classification": CLASSIFICATION,
        "models": [model_descriptor(m) for m in MODELS],
        ...
    }
```

The model selector is injected dynamically because the registry is not known at
import time; see [8.4 Step 5](#step-5-model-selector). If `MODELS` is empty,
`get_catalog()` should omit the classification operation or return an empty
`classification` list. Do not emit a `select` parameter with no choices;
`_validate_params()` would reject every value.

### 8.3 Model adapter contract (source TBD)

The model source is not decided yet. The lab should depend on an adapter
interface, not on a specific library.

Create `pipeline_lab/models.py` when the source is chosen:

```python
"""Model adapters for the lab. The concrete source is TBD."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class Prediction:
    class_id: int
    class_name: str
    probabilities: list[float] | None = None


class ModelAdapter(Protocol):
    id: str
    name: str
    description: str
    accepts: list[str]          # ["features"] recommended, or ["image"]

    def load(self) -> None:
        """Load weights / artifacts once."""

    def predict(self, payload: Any) -> Prediction:
        """Return one prediction for one image."""
```

A placeholder registry:

```python
MODELS: list[ModelAdapter] = []
MODEL_INDEX: dict[str, ModelAdapter] = {}


def register_model(adapter: ModelAdapter) -> None:
    if adapter.id in MODEL_INDEX:
        raise ValueError(f"Duplicate model id {adapter.id!r}")
    MODELS.append(adapter)
    MODEL_INDEX[adapter.id] = adapter
```

When the source is decided, register exactly one adapter, for example:

```python
# Illustrative only — the actual loader depends on the chosen source.
register_model(
    MyModelAdapter(
        id="default",
        name="Default classifier",
        description="Classifier trained by traffic_sign/train.py",
        accepts=["features"],
    )
)
```

Do not import heavy model libraries at module import time if they are optional.
Load lazily in `ModelAdapter.load()`.

`models.py` must not import `engine.py`; import `models` from `engine.py` (at
the top, or inside `get_catalog()` / `_execute_operation()`) to avoid a circular
import.

#### Model source decision record

Fill this in when the source is chosen:

| Question | Decision |
|---|---|
| Source type | TBD: sklearn/joblib, ONNX, custom callable, other |
| File location | TBD: trusted local path, never uploaded through the API |
| Input | TBD: `features` or `image` |
| Output | `class_id`, `class_name`, optional `probabilities` |
| Preprocessing expected | TBD |
| Determinism requirements | TBD |

### 8.4 Backend integration

#### Step 1: ensure the feature artifact carries the vector

`_execute_features()` currently returns a `feature` dict with `total`, `shape`,
`families`, `stats`, `sample`, `vector_url`, and `csv_url`. It does **not**
include the full vector in `Artifact.data`.

Do **not** add the full vector to the `feature` dict: `run_experiment()` copies
that dict into `manifest.json`, so a HOG vector would bloat every manifest.
Instead, return the vector separately and wrap it in the artifact:

```python
def _execute_features(...) -> tuple[dict[str, Any], str | None, list[dict[str, Any]], np.ndarray]:
    ...
    return feature, primary, images, vector
```

In the feature branch of `_execute_operation()`:

```python
feature, primary_url, feature_images, vector = _execute_features(
    stage, np.asarray(crop), exp_id, outdir, prefix, mask=mask
)
...
artifact = Artifact(
    stage_id=stage["id"],
    label=stage["label"],
    kind="features",
    data={"feature": feature, "vector": vector},   # ← wrapper, not the manifest dict
    ports=["features"],
    primary_url=primary_url,
)
```

Then a classification stage can read:

```python
if input_artifact.kind == "features":
    vector = np.asarray(input_artifact.data["vector"], dtype=np.float32)
    prediction = adapter.predict(vector)
else:
    prediction = adapter.predict(input_artifact.data)
```

`_artifact_outputs()` still receives `feature=feature` separately, so the
Feature Explorer and downloads are unchanged. The JSON/CSV files remain
available for download.

#### Step 2: dispatch branch

Add to `_execute_operation()`:

```python
elif op["category"] == "classification":
    # app.py puts LAB_DIR on sys.path, so the lab modules import top-level.
    # If you import engine differently, use traffic_sign.pipeline_lab.models.
    import models

    model_id = str(stage["params"]["model"])
    adapter = models.MODEL_INDEX.get(model_id)
    if adapter is None:
        raise LabError(
            f"Unknown model {model_id!r}.",
            suggestion="Reload the page and choose a registered model.",
        )

    adapter.load()
    if input_artifact.kind == "features":
        vector = np.asarray(input_artifact.data["vector"], dtype=np.float32)
        prediction = adapter.predict(vector)
    else:
        prediction = adapter.predict(input_artifact.data)

    prediction_url = _save_json_output(
        outdir,
        exp_id,
        f"{prefix}_prediction.json",
        {
            "class_id": int(prediction.class_id),
            "class_name": prediction.class_name,
            "probabilities": prediction.probabilities,
        },
    )
    # Keep the stage preview an image. If primary_url were the JSON file,
    # run.js/history.js would try to render it as an <img> and the final
    # output/comparison would break.
    primary_url = input_artifact.primary_url
    metrics = {
        "model": model_id,
        "class_id": int(prediction.class_id),
        "class_name": prediction.class_name,
        "prediction_url": prediction_url,
    }
    artifact = Artifact(
        stage_id=stage["id"],
        label=stage["label"],
        kind="prediction",
        data={
            "class_id": int(prediction.class_id),
            "class_name": prediction.class_name,
            "probabilities": prediction.probabilities,
            "url": prediction_url,
        },
        ports=["prediction"],
        primary_url=primary_url,
    )
```

`_save_json_output` is a small helper you add next to `_write_json`:

```python
def _save_json_output(
    outdir: Path,
    exp_id: str,
    filename: str,
    obj: Any,
) -> str:
    _write_json(outdir / filename, obj)
    return _url(exp_id, filename)
```

#### Step 3: artifact previews

Add a branch to `_artifact_outputs()`:

```python
elif artifact.kind == "prediction":
    add("prediction", "prediction JSON", metrics.get("prediction_url"))
```

#### Step 4: manifest field

Add `"prediction": None` to the stage record in `run_experiment()`:

```python
record: dict[str, Any] = {
    ...
    "segmentation": None,
    "feature": None,
    "prediction": None,       # ← new
    ...
}
```

Include `prediction` in the `_execute_operation()` payload:

```python
return artifact, {
    "images": images,
    "metrics": metrics,
    "notes": notes,
    "segmentation": None,
    "feature": None,
    "prediction": {
        "class_id": int(prediction.class_id),
        "class_name": prediction.class_name,
        "probabilities": prediction.probabilities,
        "url": primary_url,
    },
    "primary": primary_url,
    "outputs": _artifact_outputs(artifact, metrics=metrics),
}
```

And copy it into the record:

```python
record.update({
    ...
    "prediction": _jsonable(payload.get("prediction")),
    ...
})
```

For every other operation, `payload.get("prediction")` is `None`. You can either
use `.get()` as shown or add `"prediction": None` to the common return payload
at the end of `_execute_operation()`.

#### Step 5: model selector

Because the registry is dynamic, build the `model` parameter in
`get_catalog()`:

```python
def get_catalog():
    models = [model_descriptor(m) for m in MODELS]
    classification = []
    if models:
        classification = [
            {
                **CLASSIFICATION[0],
                "params": [
                    _param(
                        "model",
                        "Model",
                        "select",
                        models[0]["id"],
                        choices=[m["id"] for m in models],
                        help="Registered model adapter.",
                    )
                ],
            }
        ]
    return {
        ...
        "classification": classification,
        "models": models,
        ...
    }
```

`model_descriptor()` should return only JSON-safe fields:

```python
def model_descriptor(adapter) -> dict[str, Any]:
    return {
        "id": adapter.id,
        "name": adapter.name,
        "description": adapter.description,
        "accepts": list(adapter.accepts),
    }
```

### 8.5 Correct labels

The correct label is already available for dataset runs:

- `app.run_dataset()` calls `dataset.classify_rel(rel)`.
- `classify_rel()` treats a numeric first path component as a class id when it
  is in `traffic_sign.common.CLASS_NAMES`.
- The result is stored in `manifest.dataset.class_id` and
  `manifest.dataset.class_name`.

Examples:

```text
0/00000_00000_00000.png  → class_id 0, "Speed Limit 20"
1/00000_00000_00001.png  → class_id 1, "Speed Limit 30"
misc/foo.png             → class_id None, "misc"
foo.png                  → class_id None, "Unlabelled"
```

Uploaded images via `POST /api/run` have `manifest.dataset = null`, so the UI
shows the correct label as “unknown”.

`labels.csv` is **not** read by `dataset.index_dataset()`. If the team wants CSV
labels, extend `dataset.py` or `app.run_dataset()` to resolve the label from the
CSV and pass it into `source_meta`. Until then, folder layout is the label
source.

### 8.6 UI: image, predicted label, correct label

No new page is needed. Add a prediction panel to the shared result detail
renderer so it appears on both Run and History.

#### Data

```text
image           stage.input.url
                or stage.segmentation.fields.img
                or manifest.original.url
predicted       stage.prediction.class_name
                or stage.prediction.class_id
correct         manifest.dataset.class_name
                or "unknown"
match           manifest.dataset.class_id != null
                and stage.prediction.class_id == manifest.dataset.class_id
```

#### Renderer

Add to `static/js/results.js`:

```javascript
function predictionStage(manifest) {
  return (manifest?.stages || []).find(
    (stage) => stage.status === "success" && stage.prediction,
  ) || null;
}

function renderPredictionPanel(manifest) {
  const stage = predictionStage(manifest);
  if (!stage) return "";
  const prediction = stage.prediction || {};
  const dataset = manifest.dataset || {};
  const imageUrl =
    stage.input?.url ||
    stage.segmentation?.fields?.img ||
    manifest.original?.url ||
    "";
  const predicted =
    prediction.class_name ?? String(prediction.class_id ?? "—");
  const correct =
    dataset.class_name ?? (dataset.class_id != null ? String(dataset.class_id) : "unknown");
  const hasTruth = dataset.class_id !== null && dataset.class_id !== undefined;
  const match = hasTruth && prediction.class_id === dataset.class_id;
  const badge = hasTruth
    ? `<span class="badge ${match ? "badge-ok" : "badge-error"}">${match ? "match" : "mismatch"}</span>`
    : `<span class="badge badge-neutral">no ground truth</span>`;

  return `<section class="panel prediction-panel">
    <div class="prediction-image">
      ${imageUrl
        ? `<button class="thumb" type="button" data-open-image="${esc(imageUrl)}" data-image-label="Prediction input">
             <img src="${esc(imageUrl)}" alt="Prediction input" loading="lazy">
           </button>`
        : `<div class="structured-input muted">No input preview</div>`}
    </div>
    <div class="prediction-labels">
      <div class="prediction-row">
        <span class="prediction-key">Predicted</span>
        <strong class="prediction-value">${esc(predicted)}</strong>
        ${badge}
      </div>
      <div class="prediction-row">
        <span class="prediction-key">Correct</span>
        <strong class="prediction-value">${esc(correct)}</strong>
      </div>
      <div class="small muted">
        ${esc(stage.short_name || stage.label || "Model prediction")} · stage ${stage.order}
      </div>
    </div>
  </section>`;
}
```

Include it in `renderManifestDetail()` after the summary bar:

```javascript
return `${header}
  ${summaryBar}
  ${renderPredictionPanel(manifest)}
  ${renderComparison(manifest, options.compareStageId, options.compareMode || "slider")}
  <div class="timeline-head"><h2>Pipeline steps</h2>...</div>
  <div class="step-list">${stages.map(renderStageRecord).join("")}</div>
  ${renderFeatureExplorer(manifest)}`;
```

Export it if you want to reuse it elsewhere:

```javascript
export { renderPredictionPanel };
```

#### Stage card badges

In `renderStageRecord()` or `renderStageOperation()`, add:

```javascript
if (stage.prediction) {
  badges.push(
    `<span class="chip"><span class="k">predicted</span><span class="v">${esc(stage.prediction.class_name ?? stage.prediction.class_id)}</span></span>`,
  );
}
```

#### Downloads

In `stageOutputData()`, expose the prediction JSON:

```javascript
if (stage.prediction?.url) {
  add({ url: stage.prediction.url, label: "prediction JSON", port: "prediction" });
}
```

#### CSS

Add to `static/css/style.css`:

```css
.prediction-panel {
  display: grid;
  grid-template-columns: minmax(140px, 220px) 1fr;
  gap: 18px;
  align-items: center;
}
.prediction-image .thumb {
  width: 100%;
  display: block;
}
.prediction-labels {
  display: grid;
  gap: 8px;
}
.prediction-row {
  display: flex;
  align-items: center;
  gap: 10px;
  flex-wrap: wrap;
}
.prediction-key {
  min-width: 76px;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: .06em;
  color: var(--muted, #64748b);
}
.prediction-value {
  font-size: 18px;
}
```

Adjust class names to match the existing design tokens.

### 8.7 Frontend registration for the new category

The classification category will not appear until these are updated:

| File | Change |
|---|---|
| `state.js` `buildOpMap()` | include `...(catalog.classification || [])` |
| `design.js` `renderCatalog()` groups | add `["classification", "Classification", "cls"]` |
| `ui.js` `categoryClass()` | map `classification` to `"cls"` |
| `ui.js` `categoryLabel()` | map `classification` to `"Classification"` |
| `state.js` `PORT_LABELS` | add `prediction` |
| `ui.js` `portLabel()` | add `prediction` |
| `design.js` `PORT_CLASS` | add `prediction: "port-prediction"` |
| `style.css` | add `.type-cls` and `.port-prediction` styles |

`state.js:buildOpMap()` currently reads only:

```javascript
[...(catalog.preprocessing || []), ...(catalog.segmentation || []), catalog.feature]
```

Add classification there or the design page will never see the operation.

### 8.8 Endpoint

No new endpoint is required. `POST /api/run-dataset` already returns the full
manifest, including the stage's `prediction` field.

If the team later wants a model-only smoke test, add:

```text
POST /api/predict
{
  "root": "...",
  "rel": "...",
  "model": "default"
}
```

That endpoint would load one image, call the adapter, and return
`{prediction: {...}, correct: {...}}`. It is optional and outside the current
scope.

### 8.9 Model inference checklist

- [ ] `pipeline_lab/models.py` created with `Prediction`, `ModelAdapter`, `MODELS`.
- [ ] One adapter registered when the source is chosen.
- [ ] `CLASSIFICATION` descriptor added.
- [ ] `CLASSIFICATION` included in `OP_INDEX` and `get_catalog()`.
- [ ] Model selector built dynamically with valid `choices`.
- [ ] Classification branch added to `_execute_operation()`.
- [ ] `prediction` field added to stage records and payload.
- [ ] `_artifact_outputs()` handles `kind="prediction"`.
- [ ] Feature artifact carries the full vector if the adapter consumes features.
- [ ] `results.js` prediction panel added and included in `renderManifestDetail()`.
- [ ] Correct label read from `manifest.dataset`.
- [ ] Uploaded images show “unknown” ground truth.
- [ ] Models are loaded only from a trusted local path.
- [ ] Smoke test shows predicted and correct labels.

---

## 9. Frontend integration checklist

Use this whenever you add an operation, port, category, or page.

| Change | Files / functions |
|---|---|
| New operation | `engine.py`: `PREPROCESSING_OPS` / `SEGMENTATION` / `FEATURE_FAMILIES` / `CLASSIFICATION` / `OP_INDEX` / `get_catalog()` |
| New category | `engine.get_catalog()`, `state.buildOpMap()`, `design.renderCatalog()`, `ui.categoryClass()`, `ui.categoryLabel()` |
| New port | `engine.PORT_LABELS`, `state.PORT_LABELS`, `ui.portLabel()`, `design.PORT_CLASS`, `engine._port_data()` if structured |
| New stage preview | `engine._artifact_outputs()`, `results.stageOutputData()` |
| New result panel | `results.renderManifestDetail()` |
| New page | `main.js:PAGES/TITLES`, `index.html` nav + section, new `static/js/<page>.js` |
| New chart | `charts.js:drawAllCharts()` and a `data-chart` renderer |
| Persistence change | bump `STORAGE_KEY` in `state.js` (`traffic-sign-lab.v3`) |

### Design-time vs run-time resolution

The frontend and backend both resolve inputs, but independently:

- `state.js:resolveForUi()` is for live design feedback.
- `engine.py:_resolve_input()` is authoritative at run time.

If they disagree, the run fails with an `InputCompatibilityError` even if the
design page looked valid. Keep these in sync:

```text
state.js   firstCompatiblePort(), providesOf(), acceptsOf(), resolveForUi()
engine.py  _accepted_ports(), _compatible_port(), _resolve_input()
```

---

## 10. API reference

### `GET /api/catalog`

Returns the full operation catalog:

```json
{
  "version": "1.0",
  "image_size": 128,
  "crop_size": [128, 128],
  "preprocessing": [],
  "segmentation": [],
  "feature": {},
  "classification": [],
  "models": [],
  "limits": {},
  "implementation": {},
  "notes": []
}
```

### `POST /api/run-dataset`

Request:

```json
{
  "root": "/path/to/Training Set",
  "rel": "0/00000_00000_00000.png",
  "pipeline": [],
  "batch": {"id": "batch-...", "index": 1, "total": 10, "label": "selected subset"}
}
```

Response:

```json
{"experiment": { /* manifest */ }}
```

### `POST /api/run`

Multipart form upload:

```text
image     PNG/JPG/JPEG file
pipeline  JSON string
```

Response: `{"experiment": {...}}`. There is no `dataset` block, so the correct
label is unavailable.

### Error shape

```json
{
  "error": {
    "message": "Human-readable problem",
    "details": "Optional technical detail",
    "suggestion": "Optional next step"
  }
}
```

`LabError` and `InputCompatibilityError` return HTTP 400. Unexpected exceptions
return HTTP 500 and print a traceback to the server console.

---

## 11. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| `Unknown operation 'x'` | Not in `OP_INDEX` | Add to the appropriate catalog list |
| `No compatible upstream output` | `accepts` / `provides` mismatch | Add the required upstream stage or fix the ports |
| `The selected input stage ... was not executed successfully` | Explicit input points at a failed stage | Fix or enable the upstream stage, or use Auto |
| `Feature extraction requires a 128x128 crop` | Input is not 128×128 | Add `preprocess(size=128)` or `segment()` |
| `Mask shape ... does not match crop shape` | New extractor mishandles masks | Validate/resize the mask in the extractor |
| `fit_circle() needs at least 3 boundary points` | Empty mask contour | Inspect `binarize()` / `boundary_points()` |
| `render_G() received no fitted model` | Upstream fit returned `None` | Adjust fit parameters or use `segment()` |
| Feature vector slice mismatch | Family missing from `EXTRACTORS` or `FeatureConfig` | Register both, with matching names |
| Catalog item missing in UI | `get_catalog()` does not expose it, or `buildOpMap()` does not read the group | Update both |
| Classification stage has no model choices | `MODELS` is empty | Register an adapter |
| Correct label always “unknown” | Run came from `/api/run` or folder has no numeric class prefix | Use `/api/run-dataset` with `0/`, `1/`, ... folders |
| `Experiment not found` | Outputs directory was cleared | Re-run |
| `Upload is too large` | File exceeds `MAX_UPLOAD_BYTES` (20 MB) | Use a smaller image |

### Debugging tips

- Run with `--debug`; unexpected stage errors print a traceback.
- Inspect `outputs/<exp_id>/manifest.json`; it records every stage's status,
  parameters, metrics, and error.
- Check the browser console for frontend module errors.
- Clear a broken experiment with `DELETE /api/experiments/<id>`.
- The dataset index is capped at 20,000 files and depth 8.

---

## 12. Known gotchas

1. **`app.js` was removed** — it was dead code that `index.html` never loaded (only `main.js` is loaded). The JS ecosystem now relies entirely on `main.js` and the other ES modules.
2. **`FeatureSet` measures slices on a blank crop.** New extractors must work
   on all-zero input.
3. **`FeatureSet` requires 128×128 uint8 BGR.** There is no silent resize.
4. **`_execute_features()` hardcodes `HistConfig` and `HoGConfig`.** New family
   params are ignored until you add their config construction.
5. **The feature artifact does not carry the full vector.** Return it separately
   and wrap it in `Artifact.data` (`{"feature": ..., "vector": ...}`) so it does
   not bloat `manifest.json`.
6. **`FeatureConfig.mask` is not used by `FeatureSet`.** The `mask=` argument is.
7. **`final` may be a feature visualisation.** It picks the last successful
   stage with a `primary` URL, and a feature stage's primary may be a HOG image.
8. **Every preprocessing stage resizes.** Stacking resizes repeatedly.
9. **`segment()` has no parameters.** Its constants are fixed in the module.
10. **`fit_circle()` / `fit_triangle()` may return `None`.** Downstream stages
    must handle it.
11. **`_port_data()` only special-cases `segresult`.** New structured artifacts
    return `artifact.data` directly.
12. **Disabled stages are skipped everywhere.** They are not input candidates.
13. **Stage ids must match `^[A-Za-z0-9_-]{1,80}$`.** The frontend generates
    `stage-<time>-<random>`.
14. **`MAX_STAGES = 60`.**
15. **Uploads are limited to 20 MB.**
16. **Outputs are written atomically.** A crash leaves `.tmp-<id>` behind, which
    `run_experiment()` removes on failure.
17. **`labels.csv` is not used by `dataset.index_dataset()`.** Folder layout is
    the label source today.
18. **The correct label is folder-derived.** A non-numeric top-level folder is
    shown as its folder name, and a root-level file is “Unlabelled”.
19. **The frontend and backend resolve inputs separately.** Keep
    `resolveForUi()` and `_resolve_input()` consistent.
20. **Saved pipelines live in `localStorage` under `traffic-sign-lab.v3`.**
    The catalog is fetched fresh on page load. Reload after adding operations,
    and bump the storage key if the stage schema changes.
21. **Do not make a JSON file the stage `primary_url`.** `finalOutput()` and
    `imageStages()` treat `primary` as an image; a JSON preview breaks the Run
    grid and the comparison viewer. Keep an image as `primary_url` and expose
    the JSON through `metrics.prediction_url` / `outputs`.

---

## 13. Quick reference: where to make each change

### Add a preprocessing method (Case A)

```text
traffic_sign/preprocessing/preprocess.py   method tuple + branch
pipeline_lab/engine.py                     PREPROCESSING_OPS entry
```

### Add a standalone preprocessing function (Case B)

```text
traffic_sign/preprocessing/<module>.py     implementation
pipeline_lab/engine.py                     PREPROCESSING descriptor + dispatch branch
```

### Add a segmentation operation

```text
traffic_sign/segmentation/segment.py       implementation (or a new module)
pipeline_lab/engine.py                     SEGMENTATION descriptor + dispatch branch
pipeline_lab/engine.py                     PORT_LABELS if a new port
static/js/state.js                         PORT_LABELS if a new port
static/js/ui.js                            portLabel() if a new port
static/js/design.js                        PORT_CLASS if a new port
```

### Add a feature family

```text
traffic_sign/feature_extraction/implementations/<name>.py   extractor
traffic_sign/feature_extraction/config.py                   config + FeatureConfig field
traffic_sign/feature_extraction/feature_set.py              EXTRACTORS entry
pipeline_lab/engine.py                                      FEATURE_FAMILIES entry
pipeline_lab/engine.py                                      _execute_features() config
static/js/results.js                                        optional visualisation
static/js/charts.js                                         optional chart
```

### Add model inference

```text
pipeline_lab/models.py                     Prediction, ModelAdapter, MODELS
pipeline_lab/engine.py                     CLASSIFICATION descriptor + OP_INDEX
pipeline_lab/engine.py                     get_catalog() classification/models
pipeline_lab/engine.py                     _execute_operation() classification branch
pipeline_lab/engine.py                     _artifact_outputs() prediction branch
pipeline_lab/engine.py                     stage record `prediction` field
pipeline_lab/engine.py                     _execute_features() return vector
pipeline_lab/engine.py                     feature artifact data wrapper
static/js/state.js                         buildOpMap(), PORT_LABELS
static/js/design.js                        catalog group, PORT_CLASS
static/js/ui.js                            categoryClass(), categoryLabel(), portLabel()
static/js/results.js                       prediction panel, stage badges, downloads
static/css/style.css                       prediction panel styles
```

### Add a new page

```text
pipeline_lab/index.html                    nav button + <section class="page">
static/js/main.js                          PAGES, TITLES
static/js/<page>.js                        render(host, actions)
static/css/style.css                       page styles
```

---

## 14. Definition of done for a new operation

A new operation is complete when:

- [ ] It appears in `GET /api/catalog` under the right category.
- [ ] It appears in the Design catalog and can be added to a pipeline.
- [ ] Its parameters render and validate in the UI.
- [ ] Design-time input resolution shows a compatible upstream source.
- [ ] The backend runs it and records `status: "success"`.
- [ ] Its outputs are saved under `outputs/<exp_id>/`.
- [ ] Its preview appears in the Run detail view.
- [ ] Its metrics and notes are useful.
- [ ] It appears in History after a run.
- [ ] A failure produces a clear message, details, and suggestion.
- [ ] The README or this document is updated if the contract changed.
