"""OWNER: Member D (Model and delivery).
Usage:
  python train.py --data DIR                # fit on folds.json train, report on val
  python train.py --data DIR --final        # fit on ALL data, save model.joblib (commit it!)
  python train.py --data DIR --augment 2    # add 2 augmented copies per train image
"""