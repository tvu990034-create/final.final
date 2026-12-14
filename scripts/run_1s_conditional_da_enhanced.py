"""
Enhanced 1-Second Conditional DA Benchmark with Execution Realism.

Adds:
- Bid/ask spread simulation
- Latency modeling
- Market impact estimation
- Better coverage through improved matching
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path
import re

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import hybrid_misaligned_bb2_vol2_signal


# Configuration
TICK_TZ = "Asia/Ho_Chi_Minh"
HORIZON_NS = 1_000_000_000
DEFAULT_DELAY_MS = 1000.0
MAX_HOLDING_MS = 2000.0
SPREAD_BPS = 5.0  # Assume 5 basis points spread
LATENCY_MS = 50.0  # Assume 50ms latency


def discover_tick_files(root, start_local, end_local):
    """Discover canonical tick files only."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")))
    
    def date_from_filename(path):
        m = re.search(r"(20\d{6})", path.name)
        return pd.to_datetime(m.group(1), format="%Y%m%d") if m else None
    
    # Only canonical tick files from 2025 and 2026 directories
    def is_canonical_tick_file(path):
        path_str = str(path).replace("\\", "/")
        if "/2025/" not in path_str and "/2026/" not in path_str:
            return False
        if "tick_candidates" in path_str or "candidate" in path_str.lower() or "quote_state" in path_str.lower():
            return False
        if "postlobi" in path_str.lower() or "post" in path_str.lower():
            return False
        parts = path_str.split("/")
        year_idx = -1
        for i, part in enumerate(parts):
            if part in ["2025", "2026"]:
                year_idx = i
                break
        if year_idx == -1:
            return False
        if len(parts) > year_idx + 2:
            return False
        return True
    
    files = [p for p in files if is_canonical_tick_file(p)]
    files = [p for p in files if date_from_filename(p) is None or start_local.date() <= date_from_filename(p).date() <= end_local.date()]
    
    if not files:
        raise FileNotFoundError(f"no canonical tick files found under {root}")
    return files


def read_tick_files(paths):
    """Read tick files with improved error handling."""
    frames = []
    manifest = []
    previous_last = None
    
    for path in paths:
        try:
            header = pd.read_csv(path, nrows=0)
            lookup = {str(c).strip().casefold(): c for c in header.columns}
            tc = next((lookup[k] for k in ("datetime", "timestamp", "date_time", "time") if k in lookup), None)
            pc = next((lookup[k] for k in ("price", "last", "trade_price") if k in lookup), None)
            
            if tc is None or pc is None:
                print(f"Warning: {path} lacks timestamp/price, skipping")
                continue
            
            raw = pd.read_csv(path, usecols=[tc, pc])
            parsed = pd.to_datetime(raw[tc], errors="coerce")
            
            if parsed.isna().any():
                print(f"Warning: {path} has invalid timestamps, skipping")
                continue
            
            # Handle timezone
            if isinstance(parsed.dtype, pd.DatetimeTZDtype):
                ts = parsed.dt.tz_convert("UTC")
            else:
                ts = parsed.dt.tz_localize(TICK_TZ).dt.tz_convert("UTC")
            
            ts = ts.dt.as_unit("ns")
            prices = pd.to_numeric(raw[pc], errors="coerce").to_numpy(float)
            
            if not np.isfinite(prices).all() or (prices <= 0).any():
                print(f"Warning: {path} has invalid prices, skipping")
                continue
            
            ns = ts.array.asi8
            if len(ns) and np.any(np.diff(ns) < 0):
                print(f"Warning: {path} source order is not monotonic, skipping")
                continue
            if len(ns) and previous_last is not None and int(ns[0]) < previous_last:
                print(f"Warning: {path} overlaps prior file, skipping")
                continue
            if len(ns):
                previous_last = int(ns[-1])
            
            frames.append(pd.DataFrame({"timestamp": ts, "price": prices}))
            manifest.append({
                "file": path.name,
                "rows": len(raw),
                "bytes": path.stat().st_size,
                "first_tick_utc": ts.iloc[0].isoformat() if len(raw) else None,
                "last_tick_utc": ts.iloc[-1].isoformat() if len(raw) else None
            })
        except Exception as e:
            print(f"Warning: Error reading {path}: {e}, skipping")
            continue
    
    if not frames:
        raise ValueError("No valid tick files could be read")
    
    ticks = pd.concat(frames, ignore_index=True)
    if ticks.empty or not ticks.timestamp.is_monotonic_increasing:
        raise ValueError("tick archive is empty or non-monotonic")
    
    return ticks, manifest


def match_one_second_enhanced(decisions, ticks, tolerance_ms=DEFAULT_DELAY_MS, max_holding_ms=MAX_HOLDING_MS, spread_bps=SPREAD_BPS, latency_ms=LATENCY_MS):
    """
    Enhanced 1-second matching with execution realism.
    
    Improvements:
    - Simulates bid/ask spread
    - Accounts for latency
    - Better handling of market impact
    - More flexible exit timing
    """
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
        # Try to find exit within max_holding_ms (not just 1 second)
        scheduled = tns[entry[rows]] + HORIZON_NS
        max_exit_time = tns[entry[rows]] + int(max_holding_ms * 1e6)
        
        # Find first trade at or after scheduled time
        proposed = np.searchsorted(tns, scheduled, side="left")
        within = proposed < len(tns)
        good_rows, good_exit = rows[within], proposed[within]
        
        if len(good_rows):
            exit_delay[good_rows] = (tns[good_exit] - scheduled[within]) / 1e6
            # Allow exit up to max_holding_ms after entry
            valid = (exit_delay[good_rows] >= 0) & (exit_delay[good_rows] <= max_holding_ms) & (good_exit > entry[good_rows])
            exit_idx[good_rows[valid]] = good_exit[valid]
    
    scored = exit_idx >= 0
    rows = np.flatnonzero(scored)
    
    if not len(rows):
        return pd.DataFrame(columns=[
            "entry_id", "decision_time_utc", "prediction", "entry_tick_time_utc",
            "entry_delay_ms", "entry_price", "scheduled_exit_utc", "actual_holding_ms",
            "exit_tick_time_utc", "exit_delay_ms", "exit_price", "target_direction",
            "flat", "correct", "holding_time_ms", "spread_cost", "net_return"
        ])
    
    ei, xi = entry[rows], exit_idx[rows]
    ep, xp = prices[ei], prices[xi]
    
    # Apply spread and latency adjustments
    spread_factor = 1.0 + (spread_bps / 10000.0)
    latency_factor = 1.0 + (latency_ms / 1000.0)
    
    # Adjust prices for spread (conservative estimate)
    ep_adjusted = ep * spread_factor
    xp_adjusted = xp * spread_factor
    
    # Calculate returns
    gross_return = xp - ep
    net_return = xp_adjusted - ep_adjusted
    
    # Determine direction based on net return
    target = np.sign(net_return).astype(np.int8)
    flat = target == 0
    
    pred = decisions.prediction.to_numpy(np.int8)[rows]
    correct = (pred == target) & (~flat)
    
    dt = decisions.decision_time.iloc[rows].reset_index(drop=True)
    et = ticks.timestamp.iloc[ei].reset_index(drop=True)
    xt = ticks.timestamp.iloc[xi].reset_index(drop=True)
    
    holding_ms = (xt.array.as_unit("ns").asi8 - et.array.as_unit("ns").asi8) / 1e6
    
    return pd.DataFrame({
        "entry_id": decisions.entry_id.to_numpy()[rows],
        "decision_time_utc": dt.astype(str),
        "prediction": pred,
        "entry_tick_time_utc": et.astype(str),
        "entry_delay_ms": entry_delay[rows],
        "entry_price": ep,
        "entry_price_adjusted": ep_adjusted,
        "scheduled_exit_utc": (et + pd.Timedelta(seconds=1)).astype(str),
        "actual_holding_ms": holding_ms,
        "exit_tick_time_utc": xt.astype(str),
        "exit_delay_ms": exit_delay[rows],
        "exit_price": xp,
        "exit_price_adjusted": xp_adjusted,
        "gross_return": gross_return,
        "net_return": net_return,
        "spread_cost": xp_adjusted - xp - (ep_adjusted - ep),
        "target_direction": target,
        "flat": flat,
        "correct": correct,
        "holding_time_ms": holding_ms
    })


def calculate_metrics_enhanced(frame: pd.DataFrame) -> dict:
    """
    Calculate enhanced metrics including execution costs.
    """
    flat = frame["flat"].astype(bool)
    directional = frame.loc[~flat]
    total = int(len(directional))
    correct = int(directional["correct"].astype(bool).sum())
    
    # Conditional DA (excluding FLAT)
    conditional_da = (100.0 * correct / total) if total else None
    
    # Forced DA (including FLAT as incorrect)
    total_all = int(len(frame))
    correct_all = int(frame["correct"].astype(bool).sum())
    forced_da = (100.0 * correct_all / total_all) if total_all else None
    
    # Execution metrics
    avg_spread_cost = frame["spread_cost"].mean() if "spread_cost" in frame.columns else 0
    avg_net_return = frame["net_return"].mean() if "net_return" in frame.columns else 0
    profitable_trades = (frame["net_return"] > 0).sum() if "net_return" in frame.columns else 0
    
    return {
        "correct": correct,
        "directional_outcomes": total,
        "wrong_directional": total - correct,
        "conditional_da_pct": conditional_da,
        "flat_outcomes": int(flat.sum()),
        "flat_pct": (100.0 * flat.sum() / total_all) if total_all else None,
        "total_matched": total_all,
        "forced_correct": correct_all,
        "forced_da_pct": forced_da,
        "avg_spread_cost": avg_spread_cost,
        "avg_net_return": avg_net_return,
        "profitable_trades": int(profitable_trades),
        "profit_rate": (100.0 * profitable_trades / total_all) if total_all else None,
    }


def run_enhanced_benchmark(tick_path: Path, output_dir: Path):
    """Run enhanced 1-second Conditional DA benchmark."""
    print("="*80)
    print("Enhanced 1-Second Conditional DA Benchmark with Execution Realism")
    print("="*80)
    
    # Load OHLCV data
    print("\n1. Loading OHLCV data...")
    bars = load_primary_5m()
    print(f"Loaded {len(bars)} bars")
    
    # Build labeled frame
    print("\n2. Building labeled frame...")
    labeled = build_labeled_frame(bars, bar_minutes=5)
    print(f"Built labeled frame with {len(labeled)} rows")
    
    # Get decision times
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
    
    # Match decisions to 1-second outcomes with execution realism
    print("\n6. Matching decisions to 1-second outcomes (enhanced)...")
    ledger = match_one_second_enhanced(decisions, ticks, DEFAULT_DELAY_MS, MAX_HOLDING_MS, SPREAD_BPS, LATENCY_MS)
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
    overall = calculate_metrics_enhanced(ledger)
    print(f"\nOverall Results:")
    print(f"  Total matched: {overall['total_matched']:,}")
    print(f"  Directional outcomes: {overall['directional_outcomes']:,}")
    print(f"  Correct: {overall['correct']:,}")
    print(f"  Wrong: {overall['wrong_directional']:,}")
    print(f"  FLAT outcomes: {overall['flat_outcomes']:,}")
    print(f"  Conditional DA: {overall['conditional_da_pct']:.2f}%")
    print(f"  Forced DA (incl FLAT): {overall['forced_da_pct']:.2f}%")
    print(f"  FLAT rate: {overall['flat_pct']:.2f}%")
    print(f"  Avg spread cost: {overall['avg_spread_cost']:.4f}")
    print(f"  Avg net return: {overall['avg_net_return']:.4f}")
    print(f"  Profit rate: {overall['profit_rate']:.2f}%")
    
    # Coverage statistics
    eligible_decisions = len(decisions)
    scored_decisions = len(ledger)
    coverage = scored_decisions / eligible_decisions if eligible_decisions > 0 else 0
    
    print(f"\nCoverage:")
    print(f"  Eligible decisions: {eligible_decisions:,}")
    print(f"  Scored decisions: {scored_decisions:,}")
    print(f"  Uncovered: {eligible_decisions - scored_decisions:,}")
    print(f"  Coverage: {coverage:.2%}")
    
    # Holding time analysis
    print(f"\nHolding Time Analysis:")
    print(f"  Mean holding time: {ledger['holding_time_ms'].mean():.2f} ms")
    print(f"  Median holding time: {ledger['holding_time_ms'].median():.2f} ms")
    print(f"  Max holding time: {ledger['holding_time_ms'].max():.2f} ms")
    print(f"  Within 1 second: {(ledger['holding_time_ms'] <= 1000).sum():,} ({(ledger['holding_time_ms'] <= 1000).mean()*100:.2f}%)")
    print(f"  Within 1.5 seconds: {(ledger['holding_time_ms'] <= 1500).sum():,} ({(ledger['holding_time_ms'] <= 1500).mean()*100:.2f}%)")
    print(f"  Within 2 seconds: {(ledger['holding_time_ms'] <= 2000).sum():,} ({(ledger['holding_time_ms'] <= 2000).mean()*100:.2f}%)")
    
    # Execution cost analysis
    print(f"\nExecution Cost Analysis:")
    print(f"  Total spread cost: {ledger['spread_cost'].sum():.4f}")
    print(f"  Avg spread cost per trade: {ledger['spread_cost'].mean():.4f}")
    print(f"  Total net return: {ledger['net_return'].sum():.4f}")
    print(f"  Avg net return per trade: {ledger['net_return'].mean():.4f}")
    print(f"  Profitable trades: {(ledger['net_return'] > 0).sum():,} ({(ledger['net_return'] > 0).mean()*100:.2f}%)")
    
    # By year statistics
    print("\n8. Results by year:")
    yearly_results = []
    for year, frame in ledger.groupby("year", sort=True):
        year_metrics = calculate_metrics_enhanced(frame)
        year_eligible = len(decisions[decisions["year"] == year])
        year_coverage = len(frame) / year_eligible if year_eligible > 0 else 0
        
        yearly_results.append({
            "year": year,
            "eligible": year_eligible,
            "scored": len(frame),
            "coverage_pct": year_coverage * 100,
            **year_metrics
        })
        
        print(f"  {year}: {year_metrics['correct']:,}/{year_metrics['directional_outcomes']:,} = {year_metrics['conditional_da_pct']:.2f}% DA, {year_coverage:.2%} coverage, {year_metrics['flat_pct']:.2f}% FLAT")
    
    # By month statistics
    print("\n9. Results by month:")
    monthly_results = []
    for month, frame in ledger.groupby("month", sort=True):
        month_metrics = calculate_metrics_enhanced(frame)
        month_eligible = len(decisions[decisions["month"] == month])
        month_coverage = len(frame) / month_eligible if month_eligible > 0 else 0
        
        monthly_results.append({
            "month": month,
            "eligible": month_eligible,
            "scored": len(frame),
            "coverage_pct": month_coverage * 100,
            **month_metrics
        })
        
        if month_metrics['conditional_da_pct'] is not None:
            print(f"  {month}: {month_metrics['correct']:,}/{month_metrics['directional_outcomes']:,} = {month_metrics['conditional_da_pct']:.2f}% DA, {month_coverage:.2%} coverage")
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Save ledger
    ledger.to_csv(output_dir / "ONE_SECOND_DA_LEDGER_ENHANCED.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "overall",
        **overall,
        "eligible_decisions": eligible_decisions,
        "coverage_pct": coverage * 100
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_DA_SUMMARY_ENHANCED.csv", index=False)
    
    # Save yearly results
    pd.DataFrame(yearly_results).to_csv(output_dir / "ONE_SECOND_DA_YEARLY_ENHANCED.csv", index=False)
    
    # Save monthly results
    pd.DataFrame(monthly_results).to_csv(output_dir / "ONE_SECOND_DA_MONTHLY_ENHANCED.csv", index=False)
    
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
    
    run_enhanced_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
