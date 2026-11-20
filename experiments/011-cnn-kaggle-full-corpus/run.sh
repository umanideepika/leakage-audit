#!/usr/bin/env bash
set -euo pipefail
# Prerequisite: subject assignments (experiment 006's run.sh builds them).
python3 -m leakaudit.experiment.run_cnn_kaggle --config configs/experiment/011-cnn-kaggle-full-corpus.yaml
