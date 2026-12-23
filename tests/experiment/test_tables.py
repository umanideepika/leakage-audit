from leakaudit.evaluation.bootstrap import ConfidenceInterval
from leakaudit.evaluation.reporting import QuantificationReport
from leakaudit.experiment.cell_runner import CellRunResult
from leakaudit.experiment.tables import render_markdown_table


def _ci(point):
    return ConfidenceInterval(point_estimate=point, lower=point - 0.01, upper=point + 0.01, confidence_level=0.95)


def _report(severity):
    return QuantificationReport(
        dataset_name="oasis1",
        leakage_type="L3",
        severity=severity,
        n_seeds=20,
        delta_inf=_ci(0.05),
        delta_deg=_ci(0.01),
        delta_tot=_ci(0.06),
        standardized_inflation=None,
        equivalence_inf=None,
        equivalence_deg=None,
        equivalence_tot=None,
        config_path="c.yaml",
        git_commit="abc",
        seed_list=tuple(range(20)),
    )


def test_render_includes_a_row_per_result():
    results = [
        CellRunResult(_report(0.0), "oasis1", "L3", 0.0, 20, 20, ()),
        CellRunResult(_report(0.5), "oasis1", "L3", 0.5, 20, 20, ()),
    ]

    table = render_markdown_table(results)

    assert table.count("\n|") >= 2  # header separator plus at least 2 data rows
    assert "0.0" in table
    assert "0.5" in table
    assert "0.0500" in table  # delta_inf point estimate for severity 0.0


def test_render_marks_undecided_when_report_is_none():
    results = [CellRunResult(None, "oasis1", "L3", 0.5, 20, 1, ((0, "only one class"),))]

    table = render_markdown_table(results)

    assert "undecided" in table
    assert "1/20" in table
