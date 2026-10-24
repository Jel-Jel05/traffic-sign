# Traffic Sign Recognition (classical IP + classical ML)

Pipeline: `preprocess (A) -> segment (De B) -> features (B + C) -> classifier (D)`

## Ownership (one branch each: feat/preprocess, feat/shape, feat/content, feat/model)
| Member | Files | Contract |
|---|---|---|
| A | `preprocess.py`, `augment.py` | `preprocess(img)->img`, `augment(img, rng)->img` |
| B | `segment.py`, `features_shape.py` | `segment(img)->(crop, mask)`, `extract_shape(img, crop, mask)->vec` |
| C | `features_content.py` | `extract_content(crop)->vec` |
| D | `train.py`, `predict.py`, `pipeline.py`, `check_submission.py`, `requirements.txt` | glue, model, delivery |

Shared (change only with team agreement): `common.py`, `evaluate.py`, `folds.json`.

## Workflow
```
pip install -r requirements.txt
python make_folds.py --data DATA      # ONCE, then commit folds.json
python train.py --data DATA           # validation report (weighted F1, confusion matrix)
python train.py --data DATA --final   # saves model.joblib, commit it
python check_submission.py --input-dir SOME_PNG_FOLDER
```

## Rules
- Keep a change only if validation F1 improves; log it in `EXPERIMENTS.md`.
- Never push a broken `main`. Open a PR, D merges one module at a time, D re-runs `check_submission.py`.
- Autograder: Python 3.13, CPU only, no network, deterministic, `.png` only.
- Do NOT push after the deadline (10 Dec 23:59). Dry run: 26 Nov.
