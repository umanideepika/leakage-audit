#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.experiment.run_experiment --config configs/experiment/002-subject-wise-split.yaml
