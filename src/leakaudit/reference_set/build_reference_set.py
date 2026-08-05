"""CLI entry point: read an M1 identity registry, construct and validate its
D_ref partition (methodology §6.1), commit the indices to
`data/processed/splits/<dataset>/` — the one path `.gitignore` allow-lists
under `data/processed/`, since methodology §10.1 requires these indices be
committed: "A result whose D_ref cannot be reconstructed is void."

    python -m leakaudit.reference_set.build_reference_set --dataset oasis1

No side effects on import: everything below runs only from `main()`.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from leakaudit.data.validate import ValidationReport
from leakaudit.reference_set.construction import (
    DEFAULT_D_REF_FRACTION,
    ReferenceSetPartition,
    construct_reference_set,
)
from leakaudit.reference_set.validate_reference_set import validate_reference_set
from leakaudit.utils.config import load_yaml
from leakaudit.utils.paths import find_repo_root, resolve

_SEED = 0  # the reference set is constructed once; this is the record of that choice
_SPLITS_DIR_REL = "data/processed/splits"


def _write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def _load_registry(root: Path, dataset_name: str) -> tuple[pd.DataFrame, Path]:
    cfg = load_yaml(resolve(f"configs/data/{dataset_name}.yaml", root))
    processed_dir = resolve(cfg["processed_dir"], root)
    path = processed_dir / "identity_registry.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found — run M1 first: "
            f"python -m leakaudit.identity.build_identity --dataset {dataset_name}"
        )
    return pd.read_csv(path), processed_dir


def _write_outputs(
    report: ValidationReport,
    result: ReferenceSetPartition,
    registry: pd.DataFrame,
    dataset: str,
    seed: int,
    d_ref_fraction: float,
    processed_dir: Path,
    splits_dir: Path,
) -> None:
    """Writes the (gitignored) diagnostic report unconditionally -- same as
    M0-M3's pattern of surfacing full diagnostics before raising. The
    committed partition file lives at the one path in this repo meant to
    hold trustworthy, git-tracked ground truth (methodology §10.1: "a result
    whose D_ref cannot be reconstructed is void"), so it is written only
    when validation actually passed -- never written, and never overwriting
    a prior good one, on a failed run.
    """
    _write_csv(report.to_frame(), processed_dir / "d_ref_validation_report.csv")

    if report.ok:
        out = registry[["image_uid", "group_id"]].merge(
            result.partition.rename("partition"), left_on="image_uid", right_index=True
        )
        out = out.rename(columns={"group_id": "subject_id"})
        out["dataset_name"] = dataset
        out["seed"] = seed
        out["d_ref_fraction_target"] = d_ref_fraction
        _write_csv(out, splits_dir / "d_ref_partition.csv")


def main() -> None:
    parser = argparse.ArgumentParser(description="Construct the M4 D_ref reference-set partition.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--d-ref-fraction", type=float, default=DEFAULT_D_REF_FRACTION)
    parser.add_argument("--seed", type=int, default=_SEED)
    args = parser.parse_args()

    root = find_repo_root()
    registry, processed_dir = _load_registry(root, args.dataset)

    result = construct_reference_set(registry, args.dataset, args.seed, args.d_ref_fraction)
    report = validate_reference_set(registry, result)

    for check in report.checks:
        print(f"[{check.status.upper():4}] {check.name}: {check.detail}")
    print(
        f"D_ref: {result.n_d_ref}/{result.n_records} records "
        f"({result.d_ref_fraction_achieved:.1%}, target {result.d_ref_fraction_target:.1%})"
    )

    splits_dir = resolve(_SPLITS_DIR_REL, root) / args.dataset
    _write_outputs(report, result, registry, args.dataset, args.seed, args.d_ref_fraction, processed_dir, splits_dir)

    report.raise_if_failed()


if __name__ == "__main__":
    main()
