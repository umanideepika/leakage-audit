#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.experiment.run_multi_model_comparison --config configs/experiment/004-multi-model-comparison.yaml
