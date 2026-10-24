#!/usr/bin/env bash
# Rebuild everything from scratch. Usage: ./retrain_all.sh path/to/train_data
set -euo pipefail
DATA="${1:?usage: ./retrain_all.sh path/to/train_data}"
[ -f folds.json ] || python make_folds.py --data "$DATA"
python train.py --data "$DATA"            # validation report
python train.py --data "$DATA" --final    # final model -> model.joblib (commit it)
