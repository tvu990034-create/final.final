"""Regression tests for the frozen forward-evaluation artifacts.

These tests verify that the committed forward ledger and summary are
internally consistent: the frozen absolute threshold (computed on
validation scores only) reproduces the reported coverage and DA without
any retraining or quantile recomputation on forward data.
"""

from pathlib import Path

import pandas as pd
import pytest

REPORTS = Path(__file__).resolve().parent.parent / "test_data" / "reports"
LEDGER = REPORTS / "ONE_SECOND_FROZEN_FORWARD_LEDGER.csv"
SUMMARY = REPORTS / "ONE_SECOND_FROZEN_FORWARD_SUMMARY.csv"

pytestmark = pytest.mark.skipif(
    not (LEDGER.exists() and SUMMARY.exists()),
    reason="forward evaluation artifacts not present",
)


@pytest.fixture(scope="module")
def ledger():
    return pd.read_csv(LEDGER)


@pytest.fixture(scope="module")
def summary():
    return pd.read_csv(SUMMARY).iloc[0]


def test_frozen_threshold_is_absolute_not_quantile(summary):
    """The recorded threshold must be a fixed float, not a coverage fraction."""
    tau = float(summary["frozen_threshold"])
    assert 0.0 < tau < 1.0
    assert summary["frozen_strategy"] == "rcomb_0.650_abs"


def test_forward_score_reproduces_coverage(ledger, summary):
    """0.5*meta_conf + 0.5*conf_dir >= tau must reproduce reported coverage."""
    tau = float(summary["frozen_threshold"])
    score = 0.5 * ledger["meta_conf"] + 0.5 * ledger["conf_dir"]
    covered = int((score >= tau).sum())
    eligible = int(summary["eligible_decisions"])
    assert covered > 0
    # coverage denominator is eligible decisions, not matched rows
    cov = covered / eligible
    assert cov == pytest.approx(float(summary["coverage_pct"]) / 100.0, abs=1e-9)


def test_forward_da_reproduces(ledger, summary):
    """Directional accuracy on covered non-flat rows must match the summary."""
    tau = float(summary["frozen_threshold"])
    score = 0.5 * ledger["meta_conf"] + 0.5 * ledger["conf_dir"]
    covered = ledger[score >= tau]
    directional = covered[~covered["flat"].astype(bool)]
    correct = int(
        (directional["final_prediction"] == directional["target_direction"]).sum()
    )
    assert len(directional) == int(summary["directional"])
    assert correct == int(summary["correct"])
    da = 100.0 * correct / len(directional)
    assert da == pytest.approx(float(summary["conditional_da_pct"]), abs=1e-9)


def test_ledger_has_no_missing_scores(ledger):
    """Every matched decision must carry finite meta/dir confidence scores."""
    assert ledger["meta_conf"].notna().all()
    assert ledger["conf_dir"].notna().all()
    assert ledger["final_prediction"].isin([-1, 0, 1]).all()


def test_forward_window_is_post_test(ledger):
    """Forward ledger must contain only decisions after the historical test end."""
    times = pd.to_datetime(ledger["decision_time_utc"], utc=True)
    assert times.min() > pd.Timestamp("2026-11-26", tz="UTC")
