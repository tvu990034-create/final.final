#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.run_monthly_1s_benchmark import (
    discover_tick_files,
    match_one_second,
    read_tick_files,
)

LOCAL_TZ = "Asia/Ho_Chi_Minh"
DEFAULT_TOLERANCES_MS = (250, 500, 1000, 2000, 5000, 10000, 30000, 60000)


def match_with_uncovered_reasons(
    decisions: pd.DataFrame,
    ticks: pd.DataFrame,
    tolerance_ms: float,
    archive_date_mask: np.ndarray | None = None,
):
    """Run the canonical matcher and classify every unmatched decision once.

    The full run precomputes archive_date_mask only once. This avoids repeatedly
    formatting all tick timestamps to strings for each tolerance in the frontier.
    """

    if tolerance_ms < 0:
        raise ValueError("tolerance_ms must be non-negative")
    required = {"entry_id", "decision_time", "prediction"}
    if not required.issubset(decisions.columns):
        raise ValueError(f"decisions missing columns: {sorted(required.difference(decisions.columns))}")
    if decisions.entry_id.duplicated().any():
        raise ValueError("decision IDs must be unique")
    if not decisions.prediction.isin([-1, 1]).all():
        raise ValueError("predictions must be hard UP/DOWN")

    tick_ns = ticks.timestamp.array.as_unit("ns").asi8
    if len(tick_ns) == 0 or np.any(np.diff(tick_ns) < 0):
        raise ValueError("ticks must be non-empty and chronological")
    decision_ns = decisions.decision_time.array.as_unit("ns").asi8

    # Distinguish a genuinely quiet day from a date absent from the archive.
    # Without this check, a later tick months after an uncovered decision is
    # misleadingly labelled ENTRY_DELAY_EXCEEDED.
    if archive_date_mask is None:
        decision_dates = decisions.decision_time.dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d")
        tick_dates = ticks.timestamp.dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d")
        archive_dates = set(tick_dates.astype(str).tolist())
        has_archive_for_date = decision_dates.isin(archive_dates).to_numpy()
    else:
        has_archive_for_date = np.asarray(archive_date_mask, dtype=bool).reshape(-1)
        if len(has_archive_for_date) != len(decisions):
            raise ValueError("archive_date_mask length must equal decision count")

    entry_idx = np.searchsorted(tick_ns, decision_ns, side="right")
    entry_exists = entry_idx < len(tick_ns)
    entry_delay = np.full(len(decisions), np.nan, dtype=float)
    candidates = np.flatnonzero(entry_exists)
    if len(candidates):
        entry_delay[candidates] = (tick_ns[entry_idx[candidates]] - decision_ns[candidates]) / 1e6

    reason = np.full(len(decisions), "NO_TICK_ARCHIVE_FOR_DECISION_DATE", dtype=object)
    reason[has_archive_for_date] = "NO_ENTRY_TRADE"
    reason[has_archive_for_date & entry_exists] = "ENTRY_DELAY_EXCEEDED"
    entry_ok = has_archive_for_date & entry_exists & (entry_delay <= tolerance_ms)
    reason[entry_ok] = "NO_EXIT_TRADE"

    entry_rows = np.flatnonzero(entry_ok)
    if len(entry_rows):
        scheduled_exit = tick_ns[entry_idx[entry_rows]] + 1_000_000_000
        exit_idx = np.searchsorted(tick_ns, scheduled_exit, side="left")
        exit_exists = exit_idx < len(tick_ns)
        existing_rows = entry_rows[exit_exists]
        existing_exit = exit_idx[exit_exists]
        reason[existing_rows] = "EXIT_DELAY_EXCEEDED"
        exit_delay = (tick_ns[existing_exit] - scheduled_exit[exit_exists]) / 1e6
        exit_ok = (exit_delay >= 0) & (exit_delay <= tolerance_ms) & (existing_exit > entry_idx[existing_rows])
        reason[existing_rows[exit_ok]] = "SCORED"

    ledger = match_one_second(decisions, ticks, tolerance_ms)
    matched_ids = set(ledger.entry_id.astype(int).tolist())
    expected_ids = set(decisions.loc[reason == "SCORED", "entry_id"].astype(int).tolist())
    if matched_ids != expected_ids:
        raise AssertionError("diagnostic reason classification does not match canonical matcher")
    reasons = pd.DataFrame({
        "entry_id": decisions.entry_id.to_numpy(),
        "reason": reason,
    })
    return ledger, reasons


def _metric_row(month: str, tolerance_ms: float, eligible: int, matched: pd.DataFrame, reasons: pd.Series):
    scored = len(matched)
    correct = int(matched.correct.sum()) if scored else 0
    flat = int(matched.flat.sum()) if scored else 0
    directional = scored - flat
    reason_counts = reasons.value_counts()
    return {
        "tolerance_ms": float(tolerance_ms),
        "month": month,
        "eligible_decisions": int(eligible),
        "scored": int(scored),
        "uncovered": int(eligible - scored),
        "coverage_pct": float(scored / eligible * 100.0) if eligible else np.nan,
        "correct": correct,
        "incorrect_directional": int(directional - correct),
        "flat": flat,
        "conditional_da_pct": float(correct / directional * 100.0) if directional else np.nan,
        "all_outcome_hit_rate_pct": float(correct / scored * 100.0) if scored else np.nan,
        "flat_rate_pct": float(flat / scored * 100.0) if scored else np.nan,
        "no_tick_archive_for_decision_date": int(reason_counts.get("NO_TICK_ARCHIVE_FOR_DECISION_DATE", 0)),
        "no_entry_trade": int(reason_counts.get("NO_ENTRY_TRADE", 0)),
        "entry_delay_exceeded": int(reason_counts.get("ENTRY_DELAY_EXCEEDED", 0)),
        "no_exit_trade": int(reason_counts.get("NO_EXIT_TRADE", 0)),
        "exit_delay_exceeded": int(reason_counts.get("EXIT_DELAY_EXCEEDED", 0)),
    }


def run(args) -> dict:
    predictions = pd.read_csv(args.prediction_ledger)
    required = {"entry_id", "decision_time_utc", "prediction"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"prediction ledger missing columns: {sorted(required.difference(predictions.columns))}")
    decisions = predictions[["entry_id", "decision_time_utc", "prediction"]].copy()
    decisions["entry_id"] = pd.to_numeric(decisions.entry_id, errors="raise").astype(np.int64)
    decisions["prediction"] = pd.to_numeric(decisions.prediction, errors="raise").astype(np.int8)
    decisions["decision_time"] = pd.to_datetime(decisions.decision_time_utc, utc=True, errors="raise")
    decisions = decisions[["entry_id", "decision_time", "prediction"]].sort_values("entry_id").reset_index(drop=True)
    if decisions.empty or decisions.entry_id.duplicated().any():
        raise ValueError("prediction ledger is empty or has duplicate decision IDs")

    start_local = decisions.decision_time.min().tz_convert(LOCAL_TZ)
    end_local = decisions.decision_time.max().tz_convert(LOCAL_TZ)
    files = discover_tick_files(args.tick_path, start_local, end_local)
    ticks, file_manifest = read_tick_files(files)

    monthly_decisions = decisions.copy()
    monthly_decisions["local_time"] = monthly_decisions.decision_time.dt.tz_convert(LOCAL_TZ)
    monthly_decisions["month"] = monthly_decisions.local_time.dt.strftime("%Y-%m")
    monthly_rows = []
    overall_rows = []

    decision_local_dates = decisions.decision_time.dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d")
    tick_local_dates = ticks.timestamp.dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m-%d")
    archive_dates = set(tick_local_dates.astype(str).tolist())
    archive_date_mask = decision_local_dates.isin(archive_dates).to_numpy()

    tolerances = tuple(sorted(set(float(x) for x in args.tolerances_ms)))
    if not tolerances or tolerances[0] < 0:
        raise ValueError("at least one non-negative tolerance is required")
    prior_scored = -1
    for tolerance in tolerances:
        ledger, reasons = match_with_uncovered_reasons(
            decisions, ticks, tolerance, archive_date_mask=archive_date_mask
        )
        if len(ledger) < prior_scored:
            raise AssertionError("coverage must be monotonic as the delay tolerance increases")
        prior_scored = len(ledger)

        if not ledger.empty:
            ledger["decision_time_utc"] = pd.to_datetime(ledger.decision_time_utc, utc=True)
            ledger["month"] = ledger.decision_time_utc.dt.tz_convert(LOCAL_TZ).dt.strftime("%Y-%m")
        reason_frame = reasons.merge(monthly_decisions[["entry_id", "month"]], on="entry_id", how="left", validate="one_to_one")

        overall_rows.append(_metric_row("ALL", tolerance, len(decisions), ledger, reason_frame.reason))
        for month, month_decisions in monthly_decisions.groupby("month", sort=True):
            month_ids = set(month_decisions.entry_id.astype(int).tolist())
            matched_month = ledger[ledger.entry_id.isin(month_ids)] if not ledger.empty else ledger
            reason_month = reason_frame.loc[reason_frame.month.eq(month), "reason"]
            monthly_rows.append(_metric_row(month, tolerance, len(month_decisions), matched_month, reason_month))

    monthly = pd.DataFrame(monthly_rows)
    overall = pd.DataFrame(overall_rows)
    archive_date_coverage = {
        "decision_dates": int(decision_local_dates.nunique()),
        "tick_archive_dates": int(len(archive_dates)),
        "decision_dates_with_tick_archive": int(decision_local_dates[decision_local_dates.isin(archive_dates)].nunique()),
    }
    canonical = overall.loc[np.isclose(overall.tolerance_ms, 1000.0)]
    if len(canonical) != 1:
        raise ValueError("coverage frontier must include the canonical 1000ms tolerance")

    report = {
        "title": "VN30F1M 1-second coverage frontier",
        "canonical_tolerance_ms": 1000,
        "canonical_result": canonical.iloc[0].replace({np.nan: None}).to_dict(),
        "method": {
            "entry": "first real trade strictly after the decision timestamp",
            "exit": "first real trade at or after actual entry timestamp plus exactly one second",
            "tolerance": "maximum permitted entry lag and exit lag, measured independently",
            "interpolation": False,
            "synthetic_prices": False,
            "flat": "excluded only from Conditional DA denominator; retained as incorrect for all-outcome hit rate",
        },
        "interpretation": (
            "Only 1000ms is the canonical 1-second benchmark tolerance. Larger tolerances are diagnostic sensitivity analyses; "
            "they increase unmatched-event waiting time and must not be presented as equivalent real-time 1-second coverage."
        ),
        "tick_data": {
            "files_loaded": len(file_manifest),
            "rows_loaded": int(len(ticks)),
            "naive_timezone_assumption": "Asia/Ho_Chi_Minh",
            "timezone_validation": {
                "DNSE_API": {"source_timezone": "GMT+7 per DNSE historical-trades API documentation", "confidence": "DOCUMENTED"},
                "HUGGINGFACE": {"source_timezone": "not documented; CSV DateTime values are naive", "confidence": "LOW — ASSUMED ASIA/HO_CHI_MINH, NOT INDEPENDENTLY VERIFIED"}
            },
            "first_tick_utc": ticks.timestamp.min().isoformat(),
            "last_tick_utc": ticks.timestamp.max().isoformat(),
            "files": file_manifest,
        },
        "overall_by_tolerance": overall.replace({np.nan: None}).to_dict("records"),
        "monthly_by_tolerance": monthly.replace({np.nan: None}).to_dict("records"),
        "archive_date_coverage": archive_date_coverage,
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    overall.to_csv(args.output_dir / "ONE_SECOND_COVERAGE_FRONTIER_OVERALL.csv", index=False, float_format="%.6f")
    monthly.to_csv(args.output_dir / "ONE_SECOND_COVERAGE_FRONTIER_MONTHLY.csv", index=False, float_format="%.6f")
    (args.output_dir / "ONE_SECOND_COVERAGE_FRONTIER.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    md = [
        "# VN30F1M — 1-second coverage frontier",
        "",
        "- Canonical metric: Conditional DA; flat outcomes are reported separately.",
        "- Canonical lookup tolerance: **1,000 ms** for entry and exit independently.",
        "- Higher tolerances below are diagnostics only; they do not redefine the canonical 1-second benchmark.",
        f"- Archive-date coverage: {archive_date_coverage['decision_dates_with_tick_archive']:,}/{archive_date_coverage['decision_dates']:,} decision dates have at least one admitted tick file ({archive_date_coverage['tick_archive_dates']:,} tick dates in the archive).",
        "- Timezone caveat: DNSE API timestamps are documented GMT+7; Hugging Face timestamps are naive and the parser assumes Asia/Ho_Chi_Minh because the dataset card provides no timezone declaration.",
        "",
        "| Max entry/exit lag (ms) | Eligible | Scored | Uncovered | Coverage | Correct | Incorrect directional | Flat | Conditional DA | All-outcome hit rate | Flat rate |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in overall.to_dict("records"):
        def pct(value):
            return "N/A" if pd.isna(value) else f"{value:.2f}%"
        md.append(
            f"| {row['tolerance_ms']:.0f} | {row['eligible_decisions']:,} | {row['scored']:,} | {row['uncovered']:,} "
            f"| {pct(row['coverage_pct'])} | {row['correct']:,} | {row['incorrect_directional']:,} | {row['flat']:,} "
            f"| {pct(row['conditional_da_pct'])} | {pct(row['all_outcome_hit_rate_pct'])} | {pct(row['flat_rate_pct'])} |"
        )
    md += [
        "",
        "## Uncovered reason codes",
        "",
        "- no_tick_archive_for_decision_date: the decision's Vietnam-local trading date has no tick file in the admitted archive.",
        "- no_entry_trade: a tick file exists for the decision date, but no later trade exists after the decision timestamp.",
        "- entry_delay_exceeded: a later same-archive-date trade exists, but its entry lag exceeds the tested cap.",
        "- no_exit_trade: entry is valid, but no later trade exists after entry + 1 second.",
        "- exit_delay_exceeded: a post-horizon trade exists, but its delay exceeds the tested cap.",
        "",
        "Monthly detail is in ONE_SECOND_COVERAGE_FRONTIER_MONTHLY.csv; the machine-readable report stores all monthly rows for each tolerance.",
        "Only the 1,000 ms row is comparable to the canonical benchmark. A wider cap is not a substitute for absent historical source data.",
        "",
    ]
    (args.output_dir / "ONE_SECOND_COVERAGE_FRONTIER.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"overall": report["overall_by_tolerance"], "tick_files": len(files), "tick_rows": len(ticks)}, indent=2))
    return report


def parse_args():
    parser = argparse.ArgumentParser(description="Measure the exact 1-second matcher coverage frontier without changing the canonical delay cap.")
    parser.add_argument("--tick-path", type=Path, required=True)
    parser.add_argument("--prediction-ledger", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("test_data/reports"))
    parser.add_argument("--tolerances-ms", type=float, nargs="+", default=list(DEFAULT_TOLERANCES_MS))
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
