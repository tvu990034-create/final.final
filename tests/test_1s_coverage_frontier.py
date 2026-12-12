from __future__ import annotations

import pandas as pd

from scripts.run_1s_coverage_frontier import match_with_uncovered_reasons


def _decisions():
    return pd.DataFrame({
        "entry_id": [1, 2, 3],
        "decision_time": pd.to_datetime([
            "2026-01-01T00:00:00Z",
            "2026-01-01T00:00:10Z",
            "2026-01-01T00:00:20Z",
        ], utc=True),
        "prediction": [1, -1, 1],
    })


def _ticks():
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01T00:00:00.100Z",
            "2026-01-01T00:00:01.100Z",
            "2026-01-01T00:00:10.100Z",
            "2026-01-01T00:00:11.200Z",
        ], utc=True),
        "price": [100.0, 100.2, 200.0, 200.0],
    })


def test_reason_codes_separate_missing_entry_and_stale_matches():
    ledger, reasons = match_with_uncovered_reasons(_decisions(), _ticks(), 50)
    assert ledger.empty
    assert reasons.reason.tolist() == [
        "ENTRY_DELAY_EXCEEDED",
        "ENTRY_DELAY_EXCEEDED",
        "NO_ENTRY_TRADE",
    ]


def test_wider_lag_cap_adds_matches_but_does_not_relabel_flat_as_correct():
    ledger, reasons = match_with_uncovered_reasons(_decisions(), _ticks(), 150)
    assert ledger.entry_id.tolist() == [1, 2]
    assert reasons.reason.tolist() == ["SCORED", "SCORED", "NO_ENTRY_TRADE"]
    assert ledger.correct.tolist() == [True, False]
    assert ledger.flat.tolist() == [False, True]
    assert ledger.target_direction.tolist() == [1, 0]


def test_all_uncovered_reasons_are_explicit():
    decisions = pd.DataFrame({
        "entry_id": [1, 2],
        "decision_time": pd.to_datetime(["2026-01-01T00:00:00Z", "2026-01-01T00:00:10Z"], utc=True),
        "prediction": [1, -1],
    })
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-01T00:00:00.010Z",
            "2026-01-01T00:00:01.100Z",
            "2026-01-01T00:00:10.010Z",
            "2026-01-01T00:00:11.200Z",
        ], utc=True),
        "price": [100.0, 100.1, 200.0, 200.1],
    })
    ledger, reasons = match_with_uncovered_reasons(decisions, ticks, 100)
    assert ledger.entry_id.tolist() == [1]
    assert reasons.reason.tolist() == ["SCORED", "EXIT_DELAY_EXCEEDED"]


def test_coverage_is_monotonic_as_lag_tolerance_increases():
    small, _ = match_with_uncovered_reasons(_decisions(), _ticks(), 50)
    large, _ = match_with_uncovered_reasons(_decisions(), _ticks(), 150)
    assert len(small) <= len(large)


def test_absent_archive_date_is_not_misreported_as_delayed_trade():
    decisions = pd.DataFrame({
        "entry_id": [10, 11],
        "decision_time": pd.to_datetime([
            "2024-01-02T02:00:00Z",
            "2026-01-02T02:00:00Z",
        ], utc=True),
        "prediction": [1, -1],
    })
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-02T02:00:00.500Z",
            "2026-01-02T02:00:01.600Z",
        ], utc=True),
        "price": [100.0, 100.1],
    })

    ledger, reasons = match_with_uncovered_reasons(decisions, ticks, 100)

    assert ledger.empty
    assert reasons.reason.tolist() == [
        "NO_TICK_ARCHIVE_FOR_DECISION_DATE",
        "ENTRY_DELAY_EXCEEDED",
    ]


def test_archive_date_coverage_counts_distinct_decision_dates():
    decisions = pd.DataFrame({
        "entry_id": [10, 11, 12],
        "decision_time": pd.to_datetime([
            "2024-01-02T02:00:00Z",
            "2024-01-02T02:05:00Z",
            "2026-01-02T02:00:00Z",
        ], utc=True),
        "prediction": [1, -1, 1],
    })
    ticks = pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2026-01-02T02:00:00.500Z",
            "2026-01-02T02:00:01.600Z",
        ], utc=True),
        "price": [100.0, 100.1],
    })
    _, reasons = match_with_uncovered_reasons(decisions, ticks, 100)

    assert reasons.reason.tolist() == [
        "NO_TICK_ARCHIVE_FOR_DECISION_DATE",
        "NO_TICK_ARCHIVE_FOR_DECISION_DATE",
        "ENTRY_DELAY_EXCEEDED",
    ]


def test_precomputed_archive_date_mask_matches_internal_classification():
    decisions = _decisions()
    ticks = _ticks()
    mask = [True, True, True]

    direct_ledger, direct_reasons = match_with_uncovered_reasons(decisions, ticks, 150)
    cached_ledger, cached_reasons = match_with_uncovered_reasons(
        decisions, ticks, 150, archive_date_mask=mask
    )

    assert direct_ledger.entry_id.tolist() == cached_ledger.entry_id.tolist()
    assert direct_reasons.reason.tolist() == cached_reasons.reason.tolist()


def test_precomputed_archive_date_mask_must_match_decision_count():
    import pytest

    with pytest.raises(ValueError, match="archive_date_mask length"):
        match_with_uncovered_reasons(_decisions(), _ticks(), 150, archive_date_mask=[True])
