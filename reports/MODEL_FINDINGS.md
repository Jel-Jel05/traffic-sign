# Model Findings, Hypotheses and Observations

Owner: Ahmed Abd Al-Jaleel (model and delivery). Status: 22 Nov 2026, before the 26 Nov dry run.
Raw numbers for every run are in [EXPERIMENTS.md](EXPERIMENTS.md); this file explains
what they mean, what we believed, and what turned out to be wrong.

## 1. Setup (what every number below is based on)

| Item | Value |
|---|---|
| Data | 6960 labelled images, 5 classes, 232 physical signs ("tracks") |
| Features | `hog_hist`: preprocess E030 (resize, CLAHE, bilateral) then colour histogram (48) + HOG (8100) = **8148 dims** |
| Validation | 5-fold CV, **grouped by track** (`make_folds.py`, `StratifiedGroupKFold`, seed 42) |
| Metric | weighted F1 (the competition metric); we also report mean ± std over folds and the pooled out-of-fold F1 |
| Pooled F1 | every image is predicted exactly once by a model that never saw its track |
| Models | scaler → optional PCA → classifier, one sklearn `Pipeline` (`pipeline.py`), run by `train.py` |
| Python | 3.13.7 locally (the autograder uses 3.13) |

Why group by track: file names are `class_track_frame`, and the ~30 frames of one track are
near-duplicates. A random split would put frames of the same sign in train and validation and
inflate the score.

### Class balance

| Class | Images | Share | Tracks |
|---|---|---|---|
| 0 Speed Limit 20 | 210 | 3.0% | 7 |
| 1 Speed Limit 30 | 2220 | 31.9% | 74 |
| 2 No Heavy Trucks | 2010 | 28.9% | 67 |
| 3 Priority at Intersection | 1320 | 19.0% | 44 |
| 4 Go Straight | 1200 | 17.2% | 40 |

The data is strongly imbalanced (about 10.6 : 1), but only Speed 20 is the outlier. It also has
only 7 physical signs, so the model effectively sees 7 examples of "20".

## 2. Harness validation

Yousef's notebook reported weighted F1 **0.9408** for preprocess E030 + `StandardScaler` +
`LinearSVC(C=0.01, balanced)` on one test fold. Our fold 0 with the same setup gives exactly
**0.9408**. So the harness (`train.py`, `folds.json`, the team's features) reproduces the team's
number, and later numbers can be trusted.

## 3. Results

Pooled out-of-fold weighted F1, no PCA unless stated, sorted best first.

| Model | PCA | Mean F1 ± std | Pooled F1 | Speed 20 F1 | Speed 20 recall |
|---|---|---|---|---|---|
| lr | no | 0.9721 ± 0.0106 | **0.9723** | 0.78 | 0.70 |
| lr (C = 0.1 / 10 / 100) | no | 0.9718 – 0.9720 | 0.9720 – 0.9721 | 0.77 – 0.78 | 0.70 |
| hgb | no | 0.9719 ± 0.0091 | 0.9720 | **0.81** | 0.70 |
| lr | 0.95 | 0.9711 ± 0.0118 | 0.9713 | 0.77 | 0.68 |
| svm (RBF, C = 10 or 100) | 0.95 | 0.9666 ± 0.0151 | 0.9671 | 0.63 | 0.47 |
| svm (RBF, C = 10 or 100) | no | 0.9651 ± 0.0153 | 0.9656 | 0.61 | 0.44 |
| linsvc (any C tried) | 0.95 | 0.9626 ± 0.0145 | 0.9630 | 0.67 | 0.54 |
| linsvc (C = 0.01 / 0.1 / default) | no | 0.9619 – 0.9623 | 0.9622 – 0.9627 | 0.62 | 0.48 |
| rf | no | 0.9570 ± 0.0156 | 0.9575 | 0.61 | 0.44 |
| hgb | 0.95 | 0.9354 ± 0.0194 | 0.9356 | 0.32 | 0.19 |
| knn | 0.95 | 0.9234 ± 0.0292 | 0.9234 | 0.27 | 0.18 |
| knn | no | 0.9223 ± 0.0300 | 0.9223 | 0.27 | 0.17 |
| rf | 0.95 | 0.9023 ± 0.0244 | 0.9022 | 0.00 | 0.00 |

Reference: the team's notebook, preprocessing + features without segmentation, one fold,
0.9408; with segmentation features 0.9342 (no gain).

## 4. Where the errors are

First run (`linsvc`, no PCA), confusion matrix rows = true, columns = predicted:

- Speed 20 ↔ Speed 30 accounts for **114 of the 243 errors**: 103 real "20" called "30",
  11 real "30" called "20".
- Second problem: **42 Speed 30 images called No Heavy Trucks** (probably degraded images
  where only the red ring survives).
- Priority, Go Straight and No Heavy Trucks sit at 0.97 – 0.99 F1 in every decent model.

With the best models (lr, hgb) Speed 20 recall improves from about 0.44 – 0.54 to **0.70**
(about 63 of 210 still missed) and its F1 to 0.78 – 0.81. That is where the whole gain over the
SVMs comes from.

Why Speed 20 vs Speed 30 is hard (reasoning, partly untested):
- Same red ring, same white inside; one digit (2 vs 3) differs.
- HOG with 8x8-pixel cells on 128x128 images sees the ring more than the small digit.
- Only 7 physical signs of class 0, so very little variety.
- Weighted F1 gives Speed 20 only 3% of the weight, but every miss also lowers Speed 30's
  precision, so it still matters.

## 5. Hypotheses: what we believed and what happened

| # | Hypothesis | Result | Status |
|---|---|---|---|
| H1 | Random splits would inflate validation F1 because frames of one track are near-duplicates | Not measured against a random split (we only used grouped folds). Reasoning is sound but we have no number for the size of the leak | Plausible, **not measured** |
| H2 | `linsvc` without PCA is the right first run, to reproduce the team's number | Fold 0 matched exactly (0.9408) | **Confirmed** |
| H3 | PCA helps a linear SVM little, and could even hurt by dropping small-variance digit detail | `linsvc` 0.9627 → 0.9630 (no effect); `lr` 0.9723 → 0.9713 (slightly worse) | **Confirmed** (no gain); the "drops digit detail" explanation is untested |
| H4 | RBF-SVM would separate fine patterns better than linear models | RBF-SVM 0.9656 beat `linsvc` 0.9627 slightly, but **lost to `lr` and `hgb` (0.972)** | **Partly wrong**: expected it to be the best model |
| H5 | PCA helps distance-based models (kNN, SVM) | kNN: +0.001 (no change); SVM: +0.0015 | **Mostly wrong**: tiny effect |
| H6 | kNN would suffer most from class imbalance (no class weights) | kNN is the worst model (0.922) with Speed 20 recall 0.17 | **Confirmed** (the dimensionality is also a likely cause, untested) |
| H7 | HGB would take 2 – 3 hours | It finished in roughly one hour | **Wrong** (too pessimistic) |
| H8 | `lr` beats `linsvc` because `C = 0.01` is over-regularised | LR is flat for C = 0.1 to 100; linsvc is flat for every C tried (0.01, 0.1, default); SVM is identical for C = 10 and 100 | **Rejected** |
| H9 | (replacement for H8) The LR vs linsvc gap comes from the loss function: LR fits all classes jointly (softmax), LinearSVC trains one-vs-rest | Not tested | **Untested** |
| H10 | Classifier tuning has little left to give | Several sweeps are flat; the training data appears separable at these C values | **Supported**, the bottleneck is features/data |
| H11 | Trees need the original features; PCA mixes them into dense components | rf 0.9575 → 0.9022 and hgb 0.9720 → 0.9356 with PCA, Speed 20 F1 collapses to 0.00 / 0.32 | **Confirmed** |
| H12 | Segmentation features improve the pipeline (team's idea) | Team notebook: 0.9408 → 0.9342; 37% of images fall back to the whole-image result, 55% of the trucks | **Not helpful so far** (Yousef's result, not ours) |

### Lessons for the report and the discussion
- A "reasonable" model choice (RBF-SVM) did not win; measuring beat intuition.
- The flat C sweeps are a result: they show the classifiers fit the training tracks perfectly,
  and the error is a generalisation problem across tracks, concentrated in Speed 20.
- Two of our own predictions were wrong (H7, H8). The log keeps them so the report can say
  what we learned.

## 6. Other observations

1. **Fold spread is large** (std 0.009 – 0.03). Class 0 has only 7 tracks, so a fold with one or
   two of them swings the score. Differences below about 0.003 between models are not
   meaningful. The SVM-with-PCA gain over `linsvc` was consistent across all 5 folds, but small.
2. **HGB is the most stable model** (lowest std, 0.0091). It is slow to train (about an hour for 5
   folds on 8148 features, using few cores) but prediction is fast, so this does not matter for
   the autograder.
3. **LR is the best cost/benefit**: same pooled F1 as HGB, trains in seconds, and the model file
   is tiny.
4. **Feature cache is keyed by feature name only.** If the extractor changes under the same name
   we must run with `--refresh`. New feature variants must get a new key in `FEATURES`.
5. **Logged commit hash does not capture uncommitted edits**; use `--note` for runs on a dirty tree.

## 7. Problems found in other parts of the repo (to raise with the owners)

| Issue | Where | Risk |
|---|---|---|
| `Optional` used but not imported (works on Python 3.14, `NameError` on 3.13) | `feature_extraction/config.py` line 41 | **Zero score** on the autograder (3.13). Confirmed by running on 3.13.7 |
| `from traffic_sign.…` imports need a package named `traffic_sign` | colleagues' files | Fails if the autograder's clone folder has another name. Needs a decision before the dry run |
| `extract_features_batch` ignores the mask | `feature_extraction/feature_set.py` | Masked features would silently be unmasked |
| `feat/preprocess` (21 Nov, adds `overlay_cleanup`) not merged, and uses `from common import` while `main` uses `traffic_sign.common` | `preprocessing/` | Merge friction |
| Team notebook builds its own folds | segmentation notebook | Numbers not comparable with `folds.json` unless it reads that file |
| `segment.py` docstring still describes the old `(crop, mask)` contract | `segmentation/segment.py` | Confusion |
| Duplicate branch `model-setup-demo` | remote | Old single-split code |

## 8. Decisions so far

- **Current final-model candidate: `lr`, no PCA** (0.9723 pooled, fast, small file). `hgb` without
  PCA is the alternative (0.9720, most stable).
- **PCA: dropped** for the main model (no gain, harmful for trees).
- **Classifier hyperparameter tuning: stopped**; further gains must come from the features and data.

## 9. Open questions and next steps

1. Delivery path (blocks everything): `predict.py`, `check_submission.py`, pinned
   `requirements.txt`, committed `model.joblib`, clean Python 3.13 test, dry run on 26 Nov.
2. Feature variants for Speed 20 vs 30, registered as new keys in `pipeline.py`: smaller HOG cells
   (6x6, 4x4), HSV instead of RGB histogram, inner-region HOG, A's `overlay_cleanup`.
3. Error analysis by track: are the missed Speed 20 images concentrated in one or two tracks?
4. Ensemble of LR and HGB (probability averaging); test H9 (softmax vs one-vs-rest).
5. Augmentation for class 0 (Abd Al-Rahman's `augment.py` is still a stub).
6. Quantify the leakage in H1 by running a random split once, for the report.

## 10. How to reproduce

```bash
python make_folds.py --data data
python train.py --data data --model linsvc --refresh     # reproduces the team number in fold 0
python train.py --data data --model lr --note "best cost/benefit"
python train.py --data data --model hgb --note "most stable, slow"
python train.py --data data --model lr --set C=10 --note "C sweep"
```

## 11. Update (2026-12-10): Canonical cleanup, left-digit HOG, and hierarchical model

On the holdout-train split (experiments 39–48 in `EXPERIMENTS.md`), cleaning the canonical inner mask (circular interior mask + dropping border-touching components + valley split for wide left digits) and adding skeleton topology + left-digit HOG with a two-stage hierarchical classifier achieved the best CV score and Speed 20 F1:

| Exp | Feature | Model | Weighted F1 (mean ± std) | Speed 20 F1 | Speed 20 recall |
|---|---|---|---|---|---|
| 39 | `hog_hist_canonical` | `lr` (C=0.1) | 0.9758 ± 0.0178 | 0.78 | 0.66 |
| 43 | `clean_hog_hist_canonical` | `lr` (C=0.1) | 0.9837 ± 0.0114 | 0.81 | 0.72 |
| 46 | `clean_hog_hist_canonical` | `soft_vote` | 0.9837 ± 0.0122 | 0.82 | 0.70 |
| 44/45/47 | `clean_hog_hist_canonical` | `hierarchical` | 0.9844 ± ~0.011 | 0.83–0.85 | 0.72–0.75 |
| **48** | **`clean_plus_digit_hog`** | **`hierarchical`** | **0.9858 ± 0.0094** | **0.86** | **0.76** |

On the full `data/raw` dataset (exp 49, commit `d9c50f3`), `clean_plus_digit_hog` + `hierarchical` (with defaults) reached **0.9862 ± 0.0060** mean F1 (**0.9863** pooled, **0.87** Speed 20 F1, **0.79** Speed 20 recall), beating the prior `hog_hist_canonical` + `lr` full-data baseline (exp 38: 0.9842 ± 0.0079, Speed 20 F1 0.83, recall 0.76).

- Most of the gain (+0.008) comes from the canonical cleanup (exp 39 → 43).
- `HierarchicalClassifier` defaults in `pipeline.py` now match exp 48 (`stage2_blocks=('inner_hog', 'digit', 'left_digit_hog')`, `stage2_equalize=True`, `stage2_C=1.0`, `C=0.1`), and `DEFAULT_FEATURE = "clean_plus_digit_hog"`.
- Reproduce with:
  ```bash
  python train.py --data data_holdout/train --feature clean_plus_digit_hog --model hierarchical
  ```
