import json
import shutil

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from leakaudit.audits.folder_duplicate_audit import run, scan_folder


def _img(seed, size=64):
    rng = np.random.default_rng(seed)
    a = gaussian_filter(rng.normal(size=(size, size)), 3)
    return Image.fromarray(((a - a.min()) / (a.max() - a.min()) * 255).astype(np.uint8))


def _save(img, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def test_audit_finds_exact_near_and_label_conflicts(tmp_path):
    root = tmp_path / "ds"
    for i in range(6):
        _save(_img(i), root / "Training" / "glioma" / f"tr{i}.png")
    for i in range(6, 10):
        _save(_img(i), root / "Testing" / "glioma" / f"te{i}.png")
    # exact copy of a train image in test
    shutil.copy(root / "Training/glioma/tr0.png", root / "Testing/glioma/copy0.png")
    # near copy (resized) of another train image in test
    _save(_img(1).resize((60, 60)).resize((64, 64)), root / "Testing" / "glioma" / "near1.png")
    # the same picture filed under a different label inside train
    (root / "Training/notumor").mkdir(parents=True)
    shutil.copy(root / "Training/glioma/tr2.png", root / "Training/notumor/dup2.png")

    meta = scan_folder(root)
    assert set(meta["split"]) == {"train", "test"} and len(meta) == 13

    s = run(root, tmp_path / "out")
    assert s["exact"]["n_test_images_with_duplicate_in_train"] == 1
    assert s["near"]["n_test_images_with_duplicate_in_train"] >= 2  # exact + resized copy
    assert s["near"]["n_groups_with_conflicting_labels"] >= 1
    assert s["exact"]["n_groups_with_conflicting_labels"] == 1
    written = json.loads((tmp_path / "out" / "metrics" / "summary.json").read_text())
    assert written["n_images"] == 13
    assert (tmp_path / "out" / "metrics" / "cross_split_duplicate_groups.csv").is_file()
