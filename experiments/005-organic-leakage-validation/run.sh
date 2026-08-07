#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.organic_validation.run_organic_validation --config configs/experiment/005-organic-leakage-validation.yaml
