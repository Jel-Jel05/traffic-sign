# Traffic Sign Recognition (classical image processing + classical ML)

Cairo University, Computer Engineering, Image Processing course project (F2026).
We classify traffic-sign images into 5 classes using only classical techniques
(no deep learning, no pretrained networks). Our code is run by an autograder on a hidden
test set and ranked by **weighted F1** against the other teams.

| Label | Class |
|---|---|
| 0 | Speed Limit 20 |
| 1 | Speed Limit 30 |
| 2 | No Heavy Trucks |
| 3 | Priority at Intersection |
| 4 | Go Straight |

## 1. Status (22 Nov 2026)

| Part | State |
|---|---|
| Preprocessing, features | Working (team's best: CLAHE + bilateral, colour histogram + HOG, 8148 dims) |
| Segmentation | Implemented, but not used in the pipeline: no gain in the team's experiments |
| Training and evaluation | Working: grouped 5-fold CV, per-class metrics, experiment log |
| Best model so far | Logistic regression, pooled weighted F1 **0.972** (gradient boosting: 0.972) |
| `predict.py`, `check_submission.py`, `tests/` | **Planned**, not written yet |
| Dry run (Phase 0) | 26 Nov, 11:59 PM |

Details and the full list of experiments, including wrong hypotheses, are in
[reports/MODEL_FINDINGS.md](reports/MODEL_FINDINGS.md) and
[reports/EXPERIMENTS.md](reports/EXPERIMENTS.md).

## 2. The pipeline

```
image (.png)
  │  preprocessing/   resize to 128x128, CLAHE, bilateral filter      (E030)
  ▼
clean image
  │  feature_extraction/   colour histogram (48) + HOG (8100)
  ▼
feature vector (8148 numbers)
  │  pipeline.py      StandardScaler -> [optional PCA] -> classifier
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
.venv\Scripts\activate            # Windows PowerShell
pip install -r requirements.txt
```

**Imports.** The team's modules import each other as `traffic_sign.<module>`, so the
repository must be importable under that name. If your folder is called `traffic-sign`
(with a hyphen), create a junction once and set the path in each new terminal (Windows):

```powershell
New-Item -ItemType Junction -Path D:\Programming\traffic_sign -Target D:\Programming\traffic-sign
$env:PYTHONPATH = "D:\Programming"
```

The autograder clones the repo into a folder with an unknown name, so how `predict.py`
finds the package is still to be decided (see "Open issues").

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

```bash
python make_folds.py --data data                 # once; commit folds.json
python train.py --data data --model lr           # 5-fold CV report + logs a row
python train.py --data data --model hgb --note "gradient boosting"
python train.py --data data --model lr --set C=10      # override a classifier parameter
python train.py --data data --model lr --final         # fit on ALL data, save the model
python predict.py --input-dir DIR --output-csv predictions.csv    # (planned)
python check_submission.py --input-dir DIR                         # (planned)
```

### `train.py` options

| Option | Meaning |
|---|---|
| `--data` | Training folder (required) |
| `--feature` | Feature set from `FEATURES` in `pipeline.py` (default `hog_hist`) |
| `--model` | `linsvc`, `svm`, `rf`, `knn`, `hgb`, `lr` |
| `--pca` | Keep this fraction of variance, e.g. `0.95` (default: no PCA) |
| `--set KEY=VALUE` | Override a classifier parameter; repeatable |
| `--final` | Fit on all data and save `models/model.joblib` instead of validating |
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

Pooled out-of-fold weighted F1, 5-fold grouped CV:

| Model | PCA | Pooled F1 | Speed 20 recall |
|---|---|---|---|
| Logistic regression | no | **0.9723** | 0.70 |
| Gradient boosting | no | 0.9720 | 0.70 |
| RBF-SVM | 0.95 | 0.9671 | 0.47 |
| Linear SVM (team notebook setup) | no | 0.9627 | 0.48 |
| Random forest | no | 0.9575 | 0.44 |
| kNN | no | 0.9223 | 0.17 |

Main limit: Speed 20 is confused with Speed 30 (only 7 physical signs of class 0, and the digit
is a small detail). Classifier tuning is saturated; further gains must come from features and data.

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
| `Optional` is used but not imported in `feature_extraction/config.py` (fails on Python 3.13) | Abd Al-Rahman Khaled | Zero score |
| How `predict.py` finds the `traffic_sign` package when the clone folder has another name | All | Zero score |
| `extract_features_batch` ignores the mask | Abd Al-Rahman Khaled | Silent wrong features |
| `feat/preprocess` (overlay cleanup) not merged; import style differs from `main` | Abd Al-Rahman Essam | Merge friction |
| Team notebooks should read `folds.json` instead of building their own folds | Yousef Wael | Numbers not comparable |

## 14. Troubleshooting

- `ModuleNotFoundError: No module named 'traffic_sign'`: see Setup (junction and `PYTHONPATH`).
- `NameError: name 'Optional' is not defined`: the open issue above (Python 3.13).
- Results look unchanged after editing preprocessing or features: run with `--refresh`.
- `... not in folds.json`: the data set changed; re-run `make_folds.py` and tell the team.