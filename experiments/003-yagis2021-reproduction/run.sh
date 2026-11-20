#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.reproductions.yagis2021.run_reproduction --config configs/experiment/003-yagis2021-reproduction.yaml
python3 -m leakaudit.reproductions.yagis2021.slice_sensitivity --config configs/experiment/003-yagis2021-reproduction.yaml
