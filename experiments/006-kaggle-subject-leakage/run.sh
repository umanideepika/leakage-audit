#!/usr/bin/env bash
set -euo pipefail
# Prerequisites (identity pipeline, decisions 0003/0004):
python3 -m leakaudit.identity.build_fuzzy_clusters --dataset kaggle_alzheimer_4class --workers 4
python3 -m leakaudit.identity.build_oasis_crosslink
python3 -m leakaudit.identity.build_subject_propagation
# The audit itself:
python3 -m leakaudit.audits.kaggle_subject_leakage --config configs/experiment/006-kaggle-subject-leakage.yaml
python3 -m leakaudit.audits.kaggle_leak_mechanism --config configs/experiment/006-kaggle-subject-leakage.yaml
