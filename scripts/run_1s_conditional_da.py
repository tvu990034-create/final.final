"""
1-Second Conditional DA Benchmark for VN30F1M.

This script evaluates the frozen 5-minute engine against 1-second tick data
outcomes, calculating Conditional DA on matched non-FLAT outcomes.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import hybrid_misaligned_bb2_vol2_signal


# Tick matching functions (adapted from run_monthly_1s_benchmark.py)
TICK_TZ = "Asia/Ho_Chi_Minh"
HORIZON_NS = 1_000_000_000
DEFAULT_DELAY_MS = 1000.0


def discover_tick_files(root, start_local, end_local):
    """Discover tick files in the given directory."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")))
    
    def date_from_filename(path):
        import re
        m = re.search(r"(20\d{6})", path.name)
        return pd.to_datetime(m.group(1), format="%Y%m%d") if m else None
    
    # Only use canonical tick files from 2025 and 2026 directories
    files = [p for p in files if "/2025/" in str(p) or "/2026/" in str(p)]
    files = [p for p in files if "tick_candidates" not in str(p) and "candidate" not in str(p).lower() and "quote_state" not in str(p).lower()]
    files = [p for p in files if date_from_filename(p) is None or start_local.date() <= date_from_filename(p).date() <= end_local.date()]
    if not files:
        raise FileNotFoundError(f"no tick files found under {root}")
    return files


def read_tick_files(paths):
    """Read tick files and return consolidated tick data."""
    frames = []
    manifest = []
    previous_last = None
    
    for path in paths:
        header = pd.read_csv(path, nrows=0)
        lookup = {str(c).strip().casefold(): c for c in header.columns}
        tc = next((lookup[k] for k in ("datetime", "timestamp", "date_time", "time") if k in lookup), None)
        pc = next((lookup[k] for k in ("price", "last", "trade_price") if k in lookup), None)
        
        if tc is None or pc is None:
            raise ValueError(f"{path} lacks timestamp/price")
        
        raw = pd.read_csv(path, usecols=[tc, pc])
        parsed = pd.to_datetime(raw[tc], errors="coerce")
        
        if parsed.isna().any():
            raise ValueError(f"{path} has invalid timestamps")
        
        # Handle timezone
        if isinstance(parsed.dtype, pd.DatetimeTZDtype):
            ts = parsed.dt.tz_convert("UTC")
        else:
            ts = parsed.dt.tz_localize(TICK_TZ).dt.tz_convert("UTC")
        
        ts = ts.dt.as_unit("ns")
        prices = pd.to_numeric(raw[pc], errors="coerce").to_numpy(float)
        
        if not np.isfinite(prices).all() or (prices <= 0).any():
            raise ValueError(f"{path} has invalid prices")
        
        ns = ts.array.asi8
        if len(ns) and np.any(np.diff(ns) < 0):
            raise ValueError(f"{path} source order is not monotonic; not sorting")
        if len(ns) and previous_last is not None and int(ns[0]) < previous_last:
            raise ValueError(f"{path} overlaps prior file")
        if len(ns):
            previous_last = int(ns[-1])
        
        frames.append(pd.DataFrame({"timestamp": ts, "price": prices}))
        manifest.append({
            "file": path.name,
            "rows": len(raw),
            "bytes": path.stat().st_size,
            "sha256": "",  # Skip for now
            "first_tick_utc": ts.iloc[0].isoformat() if len(raw) else None,
            "last_tick_utc": ts.iloc[-1].isoformat() if len(raw) else None
        })
    
    ticks = pd.concat(frames, ignore_index=True)
    if ticks.empty or not ticks.timestamp.is_monotonic_increasing:
        raise ValueError("tick archive is empty or non-monotonic")
    
    return ticks, manifest


def match_one_second(decisions, ticks, tolerance_ms=DEFAULT_DELAY_MS):
    """Match decisions to 1-second tick outcomes."""
    if tolerance_ms < 0:
        raise ValueError("negative tolerance")
    if decisions.entry_id.duplicated().any() or not decisions.prediction.isin([-1, 1]).all():
        raise ValueError("decision IDs must be unique and predictions hard UP/DOWN")
    
    tns = ticks.timestamp.array.as_unit("ns").asi8
    prices = ticks.price.to_numpy(float)
    if len(tns) == 0 or np.any(np.diff(tns) < 0):
        raise ValueError("ticks must be non-empty and monotonic")
    
    dns = decisions.decision_time.array.as_unit("ns").asi8
    entry = np.searchsorted(tns, dns, side="right")
    entry_ok = entry < len(tns)
    entry_delay = np.full(len(decisions), np.nan)
    
    candidates = np.flatnonzero(entry_ok)
    if len(candidates):
        entry_delay[candidates] = (tns[entry[candidates]] - dns[candidates]) / 1e6
        entry_ok[candidates] &= entry_delay[candidates] <= tolerance_ms
    
    exit_idx = np.full(len(decisions), -1, dtype=np.int64)
    exit_delay = np.full(len(decisions), np.nan)
    rows = np.flatnonzero(entry_ok)
    
    if len(rows):
        scheduled = tns[entry[rows]] + HORIZON_NS
        proposed = np.searchsorted(tns, scheduled, side="left")
        within = proposed < len(tns)
        good_rows, good_exit = rows[within], proposed[within]
        
        if len(good_rows):
            exit_delay[good_rows] = (tns[good_exit] - scheduled[within]) / 1e6
            valid = (exit_delay[good_rows] >= 0) & (exit_delay[good_rows] <= tolerance_ms) & (good_exit > entry[good_rows])
            exit_idx[good_rows[valid]] = good_exit[valid]
    
    scored = exit_idx >= 0
    rows = np.flatnonzero(scored)
    
    if not len(rows):
        return pd.DataFrame(columns=[
            "entry_id", "decision_time_utc", "prediction", "entry_tick_time_utc",
            "entry_delay_ms", "entry_price", "scheduled_exit_utc", "actual_holding_ms",
            "exit_tick_time_utc", "exit_delay_ms", "exit_price", "target_direction",
            "flat", "correct"
        ])
    
    ei, xi = entry[rows], exit_idx[rows]
    ep, xp = prices[ei], prices[xi]
    target = np.sign(xp - ep).astype(np.int8)
    flat = target == 0
    pred = decisions.prediction.to_numpy(np.int8)[rows]
    correct = (pred == target) & (~flat)
    
    dt = decisions.decision_time.iloc[rows].reset_index(drop=True)
    et = ticks.timestamp.iloc[ei].reset_index(drop=True)
    xt = ticks.timestamp.iloc[xi].reset_index(drop=True)
    
    return pd.DataFrame({
        "entry_id": decisions.entry_id.to_numpy()[rows],
        "decision_time_utc": dt.astype(str),
        "prediction": pred,
        "entry_tick_time_utc": et.astype(str),
        "entry_delay_ms": entry_delay[rows],
        "entry_price": ep,
        "scheduled_exit_utc": (et + pd.Timedelta(seconds=1)).astype(str),
        "actual_holding_ms": (xt.array.as_unit("ns").asi8 - et.array.as_unit("ns").asi8) / 1e6,
        "exit_tick_time_utc": xt.astype(str),
        "exit_delay_ms": exit_delay[rows],
        "exit_price": xp,
        "target_direction": target,
        "flat": flat,
        "correct": correct
    })


def score_summary(frame: pd.DataFrame) -> dict:
    """Calculate summary statistics."""
    flat = frame["flat"].astype(bool)
    directional = frame.loc[~flat]
    total = int(len(directional))
    correct = int(directional["correct"].astype(bool).sum())
    
    return {
        "correct": correct,
        "directional_outcomes": total,
        "wrong_directional": total - correct,
        "conditional_da_pct": (100.0 * correct / total) if total else None,
        "flat_outcomes": int(flat.sum()),
        "total_matched": int(len(frame)),
    }


def run_benchmark(tick_path: Path, output_dir: Path):
    """Run the 1-second Conditional DA benchmark."""
    print("="*80)
    print("1-Second Conditional DA Benchmark")
    print("="*80)
    
    # Load OHLCV data
    print("\n1. Loading OHLCV data...")
    bars = load_primary_5m()
    print(f"Loaded {len(bars)} bars")
    
    # Build labeled frame
    print("\n2. Building labeled frame...")
    labeled = build_labeled_frame(bars, bar_minutes=5)
    print(f"Built labeled frame with {len(labeled)} rows")
    
    # Get decision times (when 5-minute candle closes)
    bar_ts = pd.to_datetime(bars["timestamp"], errors="coerce", utc=True)
    if bar_ts.isna().any() or not bar_ts.is_monotonic_increasing:
        raise ValueError("invalid/non-monotonic source OHLCV timestamps")
    
    # OOS period: 2024 onwards
    oos = bar_ts.dt.year.to_numpy() >= 2024
    if not oos.any():
        raise RuntimeError("no 2024+ OOS decision universe")
    
    decision_time = bar_ts + pd.Timedelta(minutes=5)
    decisions = pd.DataFrame({
        "entry_id": np.flatnonzero(oos).astype(np.int64),
        "decision_time": decision_time[oos],
    })
    decisions["local_time"] = decisions.decision_time.dt.tz_convert(TICK_TZ)
    decisions["month"] = decisions.local_time.dt.strftime("%Y-%m")
    decisions["year"] = decisions.local_time.dt.strftime("%Y")
    
    print(f"\n3. OOS decisions: {len(decisions):,}")
    print(f"   Date range: {decisions['local_time'].min()} to {decisions['local_time'].max()}")
    
    # Generate predictions using frozen engine
    print("\n4. Generating predictions with frozen engine...")
    predictions = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    
    # Add predictions to decisions
    decisions["prediction"] = predictions[oos]
    decisions = decisions[decisions["prediction"].isin([-1, 1])].copy()
    
    print(f"   Valid predictions: {len(decisions):,}")
    
    # Discover and read tick files
    print("\n5. Loading tick data...")
    local_min = decisions.local_time.min()
    local_max = decisions.local_time.max()
    
    tick_files = discover_tick_files(tick_path, local_min, local_max)
    print(f"   Found {len(tick_files)} tick files")
    
    ticks, file_manifest = read_tick_files(tick_files)
    print(f"   Loaded {len(ticks):,} ticks")
    print(f"   Date range: {ticks.timestamp.min()} to {ticks.timestamp.max()}")
    
    # Match decisions to 1-second outcomes
    print("\n6. Matching decisions to 1-second outcomes...")
    ledger = match_one_second(decisions, ticks, DEFAULT_DELAY_MS)
    print(f"   Matched {len(ledger):,} decisions")
    
    if ledger.empty:
        print("   No matches found!")
        return
    
    # Add time information
    ledger["decision_time_utc"] = pd.to_datetime(ledger.decision_time_utc, utc=True)
    ledger["local_time"] = ledger.decision_time_utc.dt.tz_convert(TICK_TZ)
    ledger["month"] = ledger.local_time.dt.strftime("%Y-%m")
    ledger["year"] = ledger.local_time.dt.strftime("%Y")
    ledger["local_date"] = ledger.local_time.dt.strftime("%Y-%m-%d")
    
    # Calculate statistics
    print("\n7. Calculating statistics...")
    
    # Overall statistics
    overall = score_summary(ledger)
    print(f"\nOverall Results:")
    print(f"  Total matched: {overall['total_matched']:,}")
    print(f"  Directional outcomes: {overall['directional_outcomes']:,}")
    print(f"  Correct: {overall['correct']:,}")
    print(f"  Wrong: {overall['wrong_directional']:,}")
    print(f"  FLAT outcomes: {overall['flat_outcomes']:,}")
    print(f"  Conditional DA: {overall['conditional_da_pct']:.2f}%")
    
    # Coverage statistics
    eligible_decisions = len(decisions)
    scored_decisions = len(ledger)
    coverage = scored_decisions / eligible_decisions if eligible_decisions > 0 else 0
    
    print(f"\nCoverage:")
    print(f"  Eligible decisions: {eligible_decisions:,}")
    print(f"  Scored decisions: {scored_decisions:,}")
    print(f"  Uncovered: {eligible_decisions - scored_decisions:,}")
    print(f"  Coverage: {coverage:.2%}")
    
    # By year statistics
    print("\n8. Results by year:")
    yearly_results = []
    for year, frame in ledger.groupby("year", sort=True):
        year_summary = score_summary(frame)
        year_eligible = len(decisions[decisions["year"] == year])
        year_coverage = len(frame) / year_eligible if year_eligible > 0 else 0
        
        yearly_results.append({
            "year": year,
            "eligible": year_eligible,
            "scored": len(frame),
            "coverage_pct": year_coverage * 100,
            **year_summary
        })
        
        print(f"  {year}: {year_summary['correct']:,}/{year_summary['directional_outcomes']:,} = {year_summary['conditional_da_pct']:.2f}% DA, {year_coverage:.2%} coverage")
    
    # By month statistics
    print("\n9. Results by month:")
    monthly_results = []
    for month, frame in ledger.groupby("month", sort=True):
        month_summary = score_summary(frame)
        month_eligible = len(decisions[decisions["month"] == month])
        month_coverage = len(frame) / month_eligible if month_eligible > 0 else 0
        
        monthly_results.append({
            "month": month,
            "eligible": month_eligible,
            "scored": len(frame),
            "coverage_pct": month_coverage * 100,
            **month_summary
        })
        
        if month_summary['conditional_da_pct'] is not None:
            print(f"  {month}: {month_summary['correct']:,}/{month_summary['directional_outcomes']:,} = {month_summary['conditional_da_pct']:.2f}% DA, {month_coverage:.2%} coverage")
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save ledger
    ledger.to_csv(output_dir / "ONE_SECOND_DA_LEDGER.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "overall",
        **overall,
        "eligible_decisions": eligible_decisions,
        "coverage_pct": coverage * 100
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_DA_SUMMARY.csv", index=False)
    
    # Save yearly results
    pd.DataFrame(yearly_results).to_csv(output_dir / "ONE_SECOND_DA_YEARLY.csv", index=False)
    
    # Save monthly results
    pd.DataFrame(monthly_results).to_csv(output_dir / "ONE_SECOND_DA_MONTHLY.csv", index=False)
    
    print(f"\n10. Results saved to {output_dir}")
    
    return {
        "overall": overall,
        "coverage": coverage,
        "yearly": yearly_results,
        "monthly": monthly_results
    }


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
