# Traffic Sign Recognition (classical image processing + classical ML)

Cairo University, Computer Engineering, Image Processing course project (F2026).
We classify traffic-sign images into 5 classes using only classical techniques
(no deep learning, no pretrained networks). Our code is run by an autograder on a hidden
test set and ranked by **weighted F1** against the other teams.
- Project report: https://docs.google.com/document/d/1eyyV7Ujxs62ER43Fm-XWQoCXojpOgt6-7CCuk3Xjeh0

| Label | Class |
|---|---|
| 0 | Speed Limit 20 |
| 1 | Speed Limit 30 |
| 2 | No Heavy Trucks |
| 3 | Priority at Intersection |
| 4 | Go Straight |

## 1. Status (10 Dec 2026 — Phase 1 Final Model)

| Part | State |
|---|---|
| Preprocessing, augmentation | Working: gated native-res restoration (`acquisition_restoration.py`: impulse median + rain-streak inpaint + channel-cast fix) + overlay/shadow cleanup (`preprocess_pipeline`, scipy odd-DCT fix) + `2×` multi-defect harsh augmentation (`augment.py`) |
| Features | Working: `clean_hog_color_canonical` (**13,074 dims** = unenhanced 168-dim spatial HSV/LAB color + 8,100 global HOG + 4,356 clean inner HOG + 126 skeleton digit + 324 `left_digit_hog`) |
| Best model (`models/model.joblib`) | **`M3h_v2` (`5.4 MB`, retrained end-to-end with acquisition restoration)**: `BlockNormalizer(block_safe_std)` + `HierarchicalClassifier` (`C=0.0001`, `stage2_C=0.005`, `stage2_equalize=False`) — 5-fold track CV **0.9912 ± 0.0041** (Class-0 F1 **0.8983**, S20 recall **86.2%**), `Test_filtered` **0.9973 (6 errs)**, `Test_augmented` **0.9852 (33 errs)**, All-29 OOD/Stress **0.9311**, **all 13,200 unseen tests pooled W-F1 = 0.9536 (S20 recall 70.7%)** |
| `predict.py`, `check_submission.py` | Working and verified deterministic (`RESULT: PASS`) |
| Phase 1 submission | 10 Dec, 11:59 PM |

Full story, experiment findings, overfitting audit, and prediction guide are in
[reports/FINAL_MODEL_FINDINGS.md](reports/FINAL_MODEL_FINDINGS.md),
[reports/MODEL_FINDINGS.md](reports/MODEL_FINDINGS.md), and
[reports/EXPERIMENTS.md](reports/EXPERIMENTS.md).

## 2. The pipeline

```
image (.png)
  │  spatial_color_features(raw)     168 dims (unenhanced HSV/LAB/red-blue chromaticity)
  │  preprocessing/                  overlay & shadow cleanup -> 128x128 canonical sign
  ▼
clean_hog_color_canonical (13,074 dims)
  │  global HOG (8100) + clean inner HOG (4356) + skeleton digit (126) + left_digit_hog (324)
  ▼
BlockNormalizer(block_safe_std, min_scale=0.05, clip=8.0)
  │  balanced per-block scaling so HOG cannot drown out color or digit features
  ▼
HierarchicalClassifier (stage2_equalize=False)
  │  Stage 1 (4-class coarse SoftVote: LR C=0.0001 + Block-PCA HGB) -> Speed Limit vs 2/3/4
  │  Stage 2 (0 vs 1 specialist SoftVote: LR C=0.005 + Block-PCA HGB) -> 20 vs 30
  ▼
class label 0-4  ->  predictions.csv  (file_name,class)
```

- `pipeline.py` is the single place that connects the stages, and both `train.py` and
  `predict.py` use it, so training and prediction cannot drift apart.
- The segmentation module (`segmentation/`) is kept for experiments. Adding its outputs
  did not improve validation F1.

## 3. Repository layout

```
predict.py            autograder entry point
requirements.txt      pinned dependencies
common.py             shared constants (IMG_SIZE, class names, SEED) and data loading
evaluate.py           weighted F1, confusion matrix, per-class report
pipeline.py           image -> features, features -> classifier
train.py              CV report, and final fit that saves models/model.joblib
make_folds.py         builds folds.json (grouped, stratified 5-fold)
experiment_log.py     appends each CV run to reports/EXPERIMENTS.md
check_submission.py   mimics the autograder (planned)
folds.json            the shared CV split, committed, never regenerated casually
retrain_all.sh        rebuild everything from scratch

preprocessing/        stage 1: image cleanup
segmentation/         stage 2: sign localisation (experimental)
feature_extraction/   stage 3: numeric features (FeatureSet, histogram, HOG)
augment.py            training-time defect simulation (stub)

models/               trained model artifacts (committed)
reports/              experiment log, findings, figures for the final report
tests/                autograder-format and unit tests (planned)
analysis/             dataset audit scripts and outputs
pipeline_lab/         developer UI for exploring the pipeline (not part of the submission)
_reading_material/    papers and guides
data/                 training images (git-ignored)
.cache/               cached feature matrices (git-ignored)
```

## 4. Ownership

One branch per change, merged through pull requests. Shared files change only with
team agreement.

| Area | Folders / files | Owner |
|---|---|---|
| Preprocessing, augmentation | `preprocessing/`, `augment.py` | Abd Al-Rahman Essam |
| Segmentation | `segmentation/` | Abd Al-Rahman Khaled |
| Feature extraction | `feature_extraction/` | Yousef Wael |
| Model, delivery, report | `pipeline.py`, `train.py`, `make_folds.py`, `experiment_log.py`, `predict.py`, `check_submission.py`, `requirements.txt`, `models/`, `reports/`, `tests/` | Ahmed Abd Al-Jaleel |
| Shared | `common.py`, `evaluate.py`, `folds.json` | Everyone (agree first) |

## 5. Setup

Requires **Python 3.13** (the autograder's version) and CPU only.

```bash
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate          # Windows PowerShell
pip install -r requirements.txt
```

**Imports.** All modules use repository-root-relative imports (e.g. `from feature_extraction.config import ...`, `from segmentation.segment import ...`), so the project works regardless of the parent folder name (`traffic-sign` or otherwise). Run scripts and notebooks from the repository root (or ensure the repo root is on `PYTHONPATH`).

## 6. Data

Training images live in `data/<label>/*.png` (label folders 0 to 4), or in one folder with a
`labels.csv` (`file_name,class`). File names are `<class>_<track>_<frame>.png`; the ~30
frames of one track are near-duplicates, so **all splitting is done by track**.

| Class | Images | Tracks |
|---|---|---|
| 0 | 210 | 7 |
| 1 | 2220 | 74 |
| 2 | 2010 | 67 |
| 3 | 1320 | 44 |
| 4 | 1200 | 40 |

The data is imbalanced (about 10.6 : 1). Models use balanced class weights.

## 7. Workflow

### Running prediction (uses committed `models/model.joblib`)

`models/model.joblib` stores both the trained pipeline and its feature key (`clean_hog_color_canonical`), so `predict.py` automatically runs the exact matching preprocessing and feature extractor:

```bash
python predict.py --input-dir path/to/images --output-csv predictions.csv
python check_submission.py --input-dir path/to/images             # verifies format + determinism (RESULT: PASS)
```

For local testing against another saved `.joblib` or a labeled holdout set:
```bash
python predict.py --input-dir DIR --output-csv out.csv --model path/to/model.joblib
python check_submission.py --input-dir DIR --labels path/to/labels.csv --model path/to/model.joblib
```

### Training & reproducing the winning model (`M3h`)

```bash
python make_folds.py --data data                 # once; commit folds.json
python train.py --data data \
  --feature clean_hog_color_canonical \
  --model hierarchical \
  --scaler block_safe_std \
  --augment 2 --augment-classes 0,1,2,3,4 \
  --set "scale__weights={'color': 0.35, 'hog': 1.0, 'inner_hog': 0.73, 'digit': 1.0, 'left_digit_hog': 1.0}" \
  --set stage2_equalize=False \
  --set C=0.0001 \
  --set stage2_C=0.005 \
  --final                                        # omit --final to run 5-fold CV + log to EXPERIMENTS.md
```

### `train.py` options

| Option | Meaning |
|---|---|
| `--data` | Training folder (required) |
| `--feature` | Feature set from `FEATURES` in `pipeline.py` (winning: `clean_hog_color_canonical`) |
| `--model` | `linsvc`, `svm`, `rf`, `knn`, `hgb`, `lr`, `lda`, `lr_svm`, `soft_vote`, `hierarchical` |
| `--scaler` | `standard`, `safe_std`, `block_l2`, `block_safe_std` |
| `--pca` | Variance fraction `(0, 1)` or integer components (default: no PCA) |
| `--augment N` | Add `N` multi-defect augmented copies per image of `--augment-classes` |
| `--augment-classes` | Comma-separated classes to augment (e.g. `0,1,2,3,4`) |
| `--set KEY=VALUE` | Override a pipeline or classifier parameter (`clf__` added if no `__`); repeatable |
| `--final` | Fit on all data and save `models/model.joblib` (or `--out PATH`) instead of validating |
| `--refresh` | Recompute features instead of using `.cache/` |
| `--note` | Free text saved in the experiment log |
| `--no-log` | Do not write to the experiment log |

### Evaluation method

- 5 folds, **grouped by track** and stratified by class, so no sign appears in two folds.
- Every image is predicted once by a model that never saw its track. The confusion matrix and
  per-class report use these pooled predictions, and we also report mean ± std over folds.
- The scaler and PCA live inside the `Pipeline`, so they are fitted on training folds only.
- Metric: weighted F1 (the competition metric); per-class F1 and Speed 20 recall are tracked
  because Speed 20 vs Speed 30 is the hardest pair.

## 8. Adding a feature set or a model

- **New feature set:** add a function to `pipeline.py` and register it under a **new name** in
  `FEATURES`. Each name has its own cache file, so changing a feature under an existing name
  silently reuses stale data; use a new name or `--refresh`.
- **New classifier:** add one entry to `clfs` in `build_model()` in `pipeline.py`, and its
  name to `--model` choices in `train.py`.
- Keep a change only if validation F1 improves, and record it (the log does this
  automatically; add a `--note`).

## 9. Results so far

5-fold track-grouped CV + independent 13,200-image test/OOD evaluation (full breakdown in [reports/FINAL_MODEL_FINDINGS.md](reports/FINAL_MODEL_FINDINGS.md)):

| Model | 5-Fold `OOF_Real` | 5-Fold `OOF_Aug` | `Test_filtered` | `Test_augmented` | All-29 OOD/Stress | Speed-20 Recall | Size |
|---|---|---|---|---|---|---|---|
| Baseline `lr` (`hog_hist`, 0×) | `0.9721` | — | — | — | — | `0.70` | — |
| `M1`: `lr_svm` (`hog_color_canonical`, 2×) | `0.9893` | `0.8361` | **`0.9978`** | `0.9860` | `0.9196` | `0.76` | `34.8 MB` |
| `M2a`: `lr_svm` (`clean_hog_color`, `d=0,ldh=.3`, 2×) | `0.9888` | `0.8362` | `0.9969` | **`0.9874`** | `0.9212` | `0.77` | `33.2 MB` |
| `M3b`: `hierarchical` (`Std`, `C=.1/1`, 2×) | `0.9894` | `0.8270` | `0.9947` | `0.9783` | `0.9177` | `0.85` | `9.4 MB` |
| `M3h` (pre-v2 preproc) | `0.9907` | `0.8518` | **`0.9978`** | `0.9844` | `0.9273` | `0.86` | `5.4 MB` |
| **`M3h_v2` (FINAL, retrained + restoration)** | **`0.9912`** | **`0.8597`** | `0.9973` | **`0.9852`** | **`0.9311`** *(13,200 pooled: **0.9536**)* | **`0.86`** *(13,200 S20-R: **70.7%**)* | **`5.4 MB`** |

## 10. Autograder contract (from the project brief)

- Repo root contains `requirements.txt`, `predict.py`, and the committed trained model.
- Run as `python predict.py --input-dir <dir> --output-csv predictions.csv`, exactly these two arguments.
- Python 3.13, CPU only, no network, non-root, deterministic (two runs give the same output).
- Process only files ending in `.png`; output header `file_name,class`; one row per `.png`;
  full file name including `.png`; integer class 0 to 4.
- **A score of zero** if the repo cannot be cloned, `requirements.txt` fails to install,
  `predict.py` crashes, or the CSV is missing or invalid.
- Only classical techniques; no deep learning.
- The autograder uses the latest commit pushed; anything after the deadline is penalised.

## 11. Conventions

- Branches: `feat/<topic>`, `fix/<topic>`, `chore/<topic>`, `docs/<topic>`. Open a pull request;
  never push a broken `main`.
- Commits: `type: short description` (`feat`, `fix`, `docs`, `chore`), body explains why.
- Determinism: fixed seeds (`SEED` in `common.py`), no timing- or thread-dependent logic.
- Never regenerate `folds.json` without telling the team; all comparisons rely on it.

## 12. Timeline

| Date | Milestone |
|---|---|
| 26 Nov, 11:59 PM | Phase 0: ungraded dry run (10% of the hidden test set) |
| 10 Dec, 11:59 PM | Final submission deadline (Phase 1) |
| 12 Dec, 2 - 4 PM | Two-hour extension (Phase 2) |
| Week 13 | Discussion day |

## 13. Open issues

| Issue | Owner | Risk |
|---|---|---|
| `extract_features_batch` ignores the mask | Abd Al-Rahman Khaled | Silent wrong features |
| `feat/preprocess` (overlay cleanup) not merged; import style differs from `main` | Abd Al-Rahman Essam | Merge friction |
| Team notebooks should read `folds.json` instead of building their own folds | Yousef Wael | Numbers not comparable |

## 14. Troubleshooting

- Results look unchanged after editing preprocessing or features: run with `--refresh`.
- `... not in folds.json`: the data set changed; re-run `make_folds.py` and tell the team.