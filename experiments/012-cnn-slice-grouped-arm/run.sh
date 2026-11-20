#!/usr/bin/env bash
set -euo pipefail
# Prerequisite: experiment 011 finished (its leak/clean predictions are reused).
python3 -m leakaudit.experiment.run_cnn_kaggle --config configs/experiment/012-cnn-slice-grouped-arm.yaml
python3 -m leakaudit.experiment.leak_decomposition
