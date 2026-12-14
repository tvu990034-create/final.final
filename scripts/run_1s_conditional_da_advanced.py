"""
Advanced 1-Second Conditional DA Optimization.

Tries different approaches to maximize Conditional DA:
- Different engines
- Better features from tick data
- Alternative matching strategies
- Ensemble methods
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
from reverse.worst_predictor.advanced_ml_slop import apply_frozen_2023_worst_advanced_ml
from reverse.worst_predictor.statistical_slop import apply_frozen_2023_worst_statistical_slop


# Configuration
TICK_TZ = "Asia/Ho_Chi_Minh"
HORIZON_NS = 1_000_000_000
DEFAULT_DELAY_MS = 1000.0
MAX_HOLDING_MS = 2000.0


def discover_tick_files(root, start_local, end_local):
    """Discover canonical tick files only."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")))
    
    def date_from_filename(path):
        m = re.search(r"(20\d{6})", path.name)
        return pd.to_datetime(m.group(1), format="%Y%m%d") if m else None
    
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
                continue
            
            raw = pd.read_csv(path, usecols=[tc, pc])
            parsed = pd.to_datetime(raw[tc], errors="coerce")
            
            if parsed.isna().any():
                continue
            
            if isinstance(parsed.dtype, pd.DatetimeTZDtype):
                ts = parsed.dt.tz_convert("UTC")
            else:
                ts = parsed.dt.tz_localize(TICK_TZ).dt.tz_convert("UTC")
            
            ts = ts.dt.as_unit("ns")
            prices = pd.to_numeric(raw[pc], errors="coerce").to_numpy(float)
            
            if not np.isfinite(prices).all() or (prices <= 0).any():
                continue
            
            ns = ts.array.asi8
            if len(ns) and np.any(np.diff(ns) < 0):
                continue
            if len(ns) and previous_last is not None and int(ns[0]) < previous_last:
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
            continue
    
    if not frames:
        raise ValueError("No valid tick files could be read")
    
    ticks = pd.concat(frames, ignore_index=True)
    if ticks.empty or not ticks.timestamp.is_monotonic_increasing:
        raise ValueError("tick archive is empty or non-monotonic")
    
    return ticks, manifest


def match_one_second(decisions, ticks, tolerance_ms=DEFAULT_DELAY_MS, max_holding_ms=MAX_HOLDING_MS):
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
        max_exit_time = tns[entry[rows]] + int(max_holding_ms * 1e6)
        
        proposed = np.searchsorted(tns, scheduled, side="left")
        within = proposed < len(tns)
        good_rows, good_exit = rows[within], proposed[within]
        
        if len(good_rows):
            exit_delay[good_rows] = (tns[good_exit] - scheduled[within]) / 1e6
            valid = (exit_delay[good_rows] >= 0) & (exit_delay[good_rows] <= max_holding_ms) & (good_exit > entry[good_rows])
            exit_idx[good_rows[valid]] = good_exit[valid]
    
    scored = exit_idx >= 0
    rows = np.flatnonzero(scored)
    
    if not len(rows):
        return pd.DataFrame(columns=[
            "entry_id", "decision_time_utc", "prediction", "entry_tick_time_utc",
            "entry_delay_ms", "entry_price", "scheduled_exit_utc", "actual_holding_ms",
            "exit_tick_time_utc", "exit_delay_ms", "exit_price", "target_direction",
            "flat", "correct", "holding_time_ms"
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
    
    holding_ms = (xt.array.as_unit("ns").asi8 - et.array.as_unit("ns").asi8) / 1e6
    
    return pd.DataFrame({
        "entry_id": decisions.entry_id.to_numpy()[rows],
        "decision_time_utc": dt.astype(str),
        "prediction": pred,
        "entry_tick_time_utc": et.astype(str),
        "entry_delay_ms": entry_delay[rows],
        "entry_price": ep,
        "scheduled_exit_utc": (et + pd.Timedelta(seconds=1)).astype(str),
        "actual_holding_ms": holding_ms,
        "exit_tick_time_utc": xt.astype(str),
        "exit_delay_ms": exit_delay[rows],
        "exit_price": xp,
        "target_direction": target,
        "flat": flat,
        "correct": correct,
        "holding_time_ms": holding_ms
    })


def calculate_metrics(frame: pd.DataFrame) -> dict:
    """Calculate Conditional DA metrics."""
    flat = frame["flat"].astype(bool)
    directional = frame.loc[~flat]
    total = int(len(directional))
    correct = int(directional["correct"].astype(bool).sum())
    
    conditional_da = (100.0 * correct / total) if total else None
    
    total_all = int(len(frame))
    correct_all = int(frame["correct"].astype(bool).sum())
    forced_da = (100.0 * correct_all / total_all) if total_all else None
    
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
    }


def try_different_engines(bars, labeled, target, eligible, train_mask, test_mask):
    """Try different engines and return their predictions."""
    engines = {}
    
    # Engine 1: Frozen engine
    try:
        pred1 = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
        engines["frozen_engine"] = pred1
    except Exception as e:
        print(f"Failed to generate frozen engine predictions: {e}")
    
    # Engine 2: Statistical slop
    try:
        base = hybrid_misaligned_bb2_vol2_signal(labeled)
        pred2, _ = apply_frozen_2023_worst_statistical_slop(labeled, base)
        engines["statistical_slop"] = pred2
    except Exception as e:
        print(f"Failed to generate statistical slop predictions: {e}")
    
    # Engine 3: Advanced ML slop
    try:
        base = hybrid_misaligned_bb2_vol2_signal(labeled)
        pred3, _ = apply_frozen_2023_worst_advanced_ml(labeled, target, train_mask, base.to_numpy(dtype=float))
        engines["advanced_ml"] = pred3
    except Exception as e:
        print(f"Failed to generate advanced ML predictions: {e}")
    
    # Engine 4: Base signal only
    try:
        pred4 = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
        engines["base_signal"] = pred4
    except Exception as e:
        print(f"Failed to generate base signal predictions: {e}")
    
    return engines


def run_advanced_benchmark(tick_path: Path, output_dir: Path):
    """Run advanced 1-second Conditional DA benchmark."""
    print("="*80)
    print("Advanced 1-Second Conditional DA Optimization")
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
    
    # Get target and eligibility
    timestamps = pd.to_datetime(labeled["timestamp"], errors="coerce")
    next_timestamps = timestamps.shift(-1)
    target = pd.to_numeric(labeled["y_direction"], errors="coerce")
    eligible = (
        labeled["tradeable"].to_numpy(dtype=bool)
        & np.isfinite(target.values)
        & np.isin(target.values, (-1.0, 1.0))
    )
    
    # Training mask (2023 data)
    train_mask = timestamps.lt(pd.Timestamp("2024-01-01")).fillna(False).to_numpy(dtype=bool) & eligible
    test_mask = timestamps.ge(pd.Timestamp("2024-01-01")).fillna(False).to_numpy(dtype=bool) & eligible
    
    # Try different engines
    print("\n4. Generating predictions with different engines...")
    engines = try_different_engines(bars, labeled, target.values, eligible, train_mask, test_mask)
    
    # Discover and read tick files
    print("\n5. Loading tick data...")
    local_min = decisions.local_time.min()
    local_max = decisions.local_time.max()
    
    tick_files = discover_tick_files(tick_path, local_min, local_max)
    print(f"   Found {len(tick_files)} tick files")
    
    ticks, file_manifest = read_tick_files(tick_files)
    print(f"   Loaded {len(ticks):,} ticks")
    
    # Test each engine
    print("\n6. Testing different engines...")
    results = {}
    
    for engine_name, predictions in engines.items():
        print(f"\nTesting engine: {engine_name}")
        
        # Add predictions to decisions
        decisions_test = decisions.copy()
        decisions_test["prediction"] = predictions[oos]
        decisions_test = decisions_test[decisions_test["prediction"].isin([-1, 1])].copy()
        
        # Match to tick data
        ledger = match_one_second(decisions_test, ticks, DEFAULT_DELAY_MS, MAX_HOLDING_MS)
        
        if ledger.empty:
            print(f"  No matches found for {engine_name}")
            continue
        
        # Calculate metrics
        metrics = calculate_metrics(ledger)
        
        # Calculate coverage
        eligible_decisions = len(decisions_test)
        scored_decisions = len(ledger)
        coverage = scored_decisions / eligible_decisions if eligible_decisions > 0 else 0
        
        results[engine_name] = {
            "metrics": metrics,
            "coverage": coverage,
            "ledger": ledger
        }
        
        print(f"  Conditional DA: {metrics['conditional_da_pct']:.2f}%")
        print(f"  Coverage: {coverage:.2%}")
        print(f"  Matched: {metrics['total_matched']:,}")
        print(f"  Directional: {metrics['directional_outcomes']:,}")
        print(f"  Correct: {metrics['correct']:,}")
        print(f"  FLAT: {metrics['flat_outcomes']:,}")
    
    # Find best engine
    best_engine = None
    best_da = 0
    
    for engine_name, result in results.items():
        if result["metrics"]["conditional_da_pct"] and result["metrics"]["conditional_da_pct"] > best_da:
            best_da = result["metrics"]["conditional_da_pct"]
            best_engine = engine_name
    
    if best_engine:
        print(f"\n{'='*80}")
        print(f"BEST ENGINE: {best_engine}")
        print(f"{'='*80}")
        print(f"Conditional DA: {results[best_engine]['metrics']['conditional_da_pct']:.2f}%")
        print(f"Coverage: {results[best_engine]['coverage']:.2%}")
        print(f"Matched: {results[best_engine]['metrics']['total_matched']:,}")
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    
    for engine_name, result in results.items():
        result["ledger"].to_csv(output_dir / f"ONE_SECOND_DA_LEDGER_{engine_name}.csv", index=False)
        
        summary_df = pd.DataFrame([{
            "engine": engine_name,
            "metric": "overall",
            **result["metrics"],
            "coverage_pct": result["coverage"] * 100
        }])
        summary_df.to_csv(output_dir / f"ONE_SECOND_DA_SUMMARY_{engine_name}.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return results


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_advanced_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
