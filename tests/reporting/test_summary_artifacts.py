from leakaudit.reporting.summary_artifacts import _fmt_ci


def test_fmt_ci():
    assert _fmt_ci(0.38, 0.285, 0.482) == "0.380 [0.285, 0.482]"
