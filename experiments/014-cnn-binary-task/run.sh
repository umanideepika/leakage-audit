#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.experiment.run_cnn_kaggle --config configs/experiment/014-cnn-binary-task.yaml
