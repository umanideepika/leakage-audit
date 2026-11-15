#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.baselines.run_nn_similarity_kaggle --config configs/experiment/008-nn-similarity-detector.yaml
