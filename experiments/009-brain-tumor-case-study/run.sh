#!/usr/bin/env bash
set -euo pipefail
python3 -m leakaudit.audits.folder_duplicate_audit --images-dir data/raw/kaggle_brain_tumor --out-dir outputs/009-brain-tumor-case-study/duplicates --workers 4
python3 -m leakaudit.baselines.run_nn_similarity_folder --images-dir data/raw/kaggle_brain_tumor --duplicates-dir outputs/009-brain-tumor-case-study/duplicates --out-dir outputs/009-brain-tumor-case-study/nn_similarity
