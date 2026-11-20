#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.experiment.run_cnn_kaggle --config configs/experiment/013-cnn-strong-recipe.yaml
