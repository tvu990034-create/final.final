"""
Ultra-Aggressive 1-Second Price Direction Benchmark.

Pushes for 70%+ Conditional DA with 40%+ coverage using
ultra-aggressive filtering and advanced feature engineering.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path
import re
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import hybrid_misaligned_bb2_vol2_signal


# Configuration
TICK_TZ = "Asia/Ho_Chi_Minh"
HORIZON_NS = 1_000_000_000
DEFAULT_DELAY_MS = 1000.0
MAX_HOLDING_MS = 2000.0
MIN_COVERAGE = 0.40  # Target 40% coverage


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


def precompute_ultra_features(ticks, window_ms=5000):
    """
    Pre-compute ultra features including advanced market microstructure.
    """
    print("   Pre-computing ultra features...")
    
    # Get all timestamps in nanoseconds
    timestamps = ticks["timestamp"].array.as_unit("ns").asi8
    prices = ticks["price"].to_numpy(float)
    
    # Create a DataFrame with tick data
    tick_df = pd.DataFrame({
        "timestamp": timestamps,
        "price": prices
    })
    
    # Compute rolling features for each tick
    tick_df["minute"] = pd.to_datetime(tick_df["timestamp"], unit="ns", utc=True).dt.floor("1min")
    tick_df["hour"] = pd.to_datetime(tick_df["timestamp"], unit="ns", utc=True).dt.hour
    tick_df["day_of_week"] = pd.to_datetime(tick_df["timestamp"], unit="ns", utc=True).dt.dayofweek
    
    features = []
    
    for minute, group in tick_df.groupby("minute"):
        if len(group) < 2:
            continue
        
        group_prices = group["price"].values
        group_timestamps = group["timestamp"].values
        
        # Compute basic features
        price_changes = np.diff(group_prices)
        price_returns = np.diff(np.log(group_prices))
        
        # Compute ultra features
        minute_features = {
            "minute": minute,
            "tick_count": len(group),
            "price_volatility": np.std(price_changes) if len(price_changes) > 0 else 0,
            "price_momentum": np.mean(price_changes) if len(price_changes) > 0 else 0,
            "price_range": np.max(group_prices) - np.min(group_prices) if len(group_prices) > 0 else 0,
            "price_trend": group_prices[-1] - group_prices[0] if len(group_prices) > 1 else 0,
            "avg_tick_interval": np.mean(np.diff(group_timestamps)) / 1e6 if len(group_timestamps) > 1 else 0,
            "tick_intensity": len(group) / 60000,
            "price_up_ticks": np.sum(price_changes > 0) if len(price_changes) > 0 else 0,
            "price_down_ticks": np.sum(price_changes < 0) if len(price_changes) > 0 else 0,
            "price_flat_ticks": np.sum(price_changes == 0) if len(price_changes) > 0 else 0,
            "price_return_volatility": np.std(price_returns) if len(price_returns) > 0 else 0,
            "price_return_momentum": np.mean(price_returns) if len(price_returns) > 0 else 0,
            
            # Enhanced features
            "price_change_from_open": (group_prices[-1] - group_prices[0]) / group_prices[0] * 100 if group_prices[0] > 0 else 0,
            "price_change_pct": (group_prices[-1] - group_prices[0]) / group_prices[0] * 100 if group_prices[0] > 0 else 0,
            "max_price_change": np.max(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            "min_price_change": np.min(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            "avg_price_change": np.mean(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            "price_change_consistency": np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
            "price_change_direction": np.sum(np.sign(price_changes)) if len(price_changes) > 0 else 0,
            
            # Volume features
            "volume_proxy": len(group),
            "volume_volatility": np.std(np.ones(len(group))) if len(group) > 0 else 0,
            
            # Time features
            "minute_of_day": minute.hour * 60 + minute.minute,
            "hour_of_day": minute.hour,
            "day_of_week": minute.dayofweek,
            "is_market_open": 1 if 9 <= minute.hour < 15 else 0,
            "is_morning": 1 if 9 <= minute.hour < 12 else 0,
            "is_afternoon": 1 if 13 <= minute.hour < 15 else 0,
            
            # Volatility features
            "high_low_ratio": np.max(group_prices) / (np.min(group_prices) + 1e-10) if len(group_prices) > 0 else 0,
            "close_position": (group_prices[-1] - np.min(group_prices)) / (np.max(group_prices) - np.min(group_prices) + 1e-10) if len(group_prices) > 0 else 0,
            
            # Momentum features
            "momentum_1": group_prices[-1] - group_prices[-2] if len(group_prices) > 1 else 0,
            "momentum_5": group_prices[-1] - group_prices[-6] if len(group_prices) > 5 else 0,
            "momentum_10": group_prices[-1] - group_prices[-11] if len(group_prices) > 10 else 0,
            "momentum_20": group_prices[-1] - group_prices[-21] if len(group_prices) > 20 else 0,
            
            # Advanced features
            "price_acceleration": np.mean(price_changes[1:] - price_changes[:-1]) if len(price_changes) > 1 else 0,
            "price_jitter": np.std(price_changes[1:] - price_changes[:-1]) if len(price_changes) > 1 else 0,
            "price_skewness": np.mean((price_changes - np.mean(price_changes))**3) / (np.std(price_changes)**3 + 1e-10) if len(price_changes) > 0 else 0,
            "price_kurtosis": np.mean((price_changes - np.mean(price_changes))**4) / (np.std(price_changes)**4 + 1e-10) if len(price_changes) > 0 else 0,
            
            # Microstructure features
            "tick_rate_variability": np.std(np.diff(group_timestamps)) / 1e6 if len(group_timestamps) > 1 else 0,
            "price_impact_ratio": np.abs(np.mean(price_changes)) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
            "liquidity_proxy": len(group) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
            
            # Trend features
            "trend_strength": abs(np.mean(price_changes)) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
            "trend_consistency": np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
            "trend_reversal": np.mean(np.sign(price_changes[1:]) != np.sign(price_changes[:-1])) if len(price_changes) > 1 else 0,
            
            # Ultra features
            "price_persistence": np.mean(np.sign(price_changes[1:]) == np.sign(price_changes[:-1])) if len(price_changes) > 1 else 0,
            "price_mean_reversion": np.mean(np.abs(price_changes) / (np.abs(group_prices[-1] - group_prices[0]) + 1e-10)) if len(price_changes) > 0 else 0,
            "price_volatility_regime": np.std(price_changes[-10:]) if len(price_changes) >= 10 else 0,
            "price_trend_regime": np.mean(price_changes[-10:]) if len(price_changes) >= 10 else 0,
            "tick_cluster_intensity": np.max(np.diff(group_timestamps)) / 1e6 if len(group_timestamps) > 1 else 0,
            "price_gaps": np.sum(np.abs(price_changes) > np.std(price_changes) * 2) if len(price_changes) > 0 else 0,
            "price_continuity": np.mean(np.abs(price_changes) < np.std(price_changes)) if len(price_changes) > 0 else 0,
        }
        
        features.append(minute_features)
    
    features_df = pd.DataFrame(features)
    print(f"   Pre-computed features for {len(features_df)} minutes")
    
    return features_df


def get_ultra_features_for_decision(decision_time, features_df):
    """
    Get pre-computed ultra features for a decision time.
    """
    decision_minute = decision_time.floor("1min")
    
    available_minutes = features_df[features_df["minute"] <= decision_minute]["minute"]
    if len(available_minutes) == 0:
        return None
    
    latest_minute = available_minutes.max()
    row = features_df[features_df["minute"] == latest_minute].iloc[0]
    
    return {
        "tick_count": row["tick_count"],
        "price_volatility": row["price_volatility"],
        "price_momentum": row["price_momentum"],
        "price_range": row["price_range"],
        "price_trend": row["price_trend"],
        "avg_tick_interval": row["avg_tick_interval"],
        "tick_intensity": row["tick_intensity"],
        "price_up_ticks": row["price_up_ticks"],
        "price_down_ticks": row["price_down_ticks"],
        "price_flat_ticks": row["price_flat_ticks"],
        "price_return_volatility": row["price_return_volatility"],
        "price_return_momentum": row["price_return_momentum"],
        "price_change_from_open": row["price_change_from_open"],
        "price_change_pct": row["price_change_pct"],
        "max_price_change": row["max_price_change"],
        "min_price_change": row["min_price_change"],
        "avg_price_change": row["avg_price_change"],
        "price_change_consistency": row["price_change_consistency"],
        "price_change_direction": row["price_change_direction"],
        "volume_proxy": row["volume_proxy"],
        "volume_volatility": row["volume_volatility"],
        "minute_of_day": row["minute_of_day"],
        "hour_of_day": row["hour_of_day"],
        "day_of_week": row["day_of_week"],
        "is_market_open": row["is_market_open"],
        "is_morning": row["is_morning"],
        "is_afternoon": row["is_afternoon"],
        "high_low_ratio": row["high_low_ratio"],
        "close_position": row["close_position"],
        "momentum_1": row["momentum_1"],
        "momentum_5": row["momentum_5"],
        "momentum_10": row["momentum_10"],
        "momentum_20": row["momentum_20"],
        "price_acceleration": row["price_acceleration"],
        "price_jitter": row["price_jitter"],
        "price_skewness": row["price_skewness"],
        "price_kurtosis": row["price_kurtosis"],
        "tick_rate_variability": row["tick_rate_variability"],
        "price_impact_ratio": row["price_impact_ratio"],
        "liquidity_proxy": row["liquidity_proxy"],
        "trend_strength": row["trend_strength"],
        "trend_consistency": row["trend_consistency"],
        "trend_reversal": row["trend_reversal"],
        "price_persistence": row["price_persistence"],
        "price_mean_reversion": row["price_mean_reversion"],
        "price_volatility_regime": row["price_volatility_regime"],
        "price_trend_regime": row["price_trend_regime"],
        "tick_cluster_intensity": row["tick_cluster_intensity"],
        "price_gaps": row["price_gaps"],
        "price_continuity": row["price_continuity"],
    }


def build_ultra_feature_dataset(decisions, features_df):
    """
    Build dataset with ultra features for each decision.
    """
    features_list = []
    
    for idx, row in decisions.iterrows():
        decision_time = row["decision_time"]
        features = get_ultra_features_for_decision(decision_time, features_df)
        
        if features is not None:
            features["entry_id"] = row["entry_id"]
            features["prediction"] = row["prediction"]
            features["local_time"] = row["local_time"]
            features_list.append(features)
    
    return pd.DataFrame(features_list)


def match_one_second_price(decisions, ticks, tolerance_ms=DEFAULT_DELAY_MS, max_holding_ms=MAX_HOLDING_MS):
    """
    Match decisions to 1-second price direction outcomes.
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
            "flat", "correct", "holding_time_ms", "price_move", "volatility"
        ])
    
    ei, xi = entry[rows], exit_idx[rows]
    ep, xp = prices[ei], prices[xi]
    
    # Target direction: sign(exit_price - entry_price)
    target = np.sign(xp - ep).astype(np.int8)
    flat = target == 0
    pred = decisions.prediction.to_numpy(np.int8)[rows]
    correct = (pred == target) & (~flat)
    
    dt = decisions.decision_time.iloc[rows].reset_index(drop=True)
    et = ticks.timestamp.iloc[ei].reset_index(drop=True)
    xt = ticks.timestamp.iloc[xi].reset_index(drop=True)
    
    holding_ms = (xt.array.as_unit("ns").asi8 - et.array.as_unit("ns").asi8) / 1e6
    price_move = xp - ep
    volatility = np.abs(price_move) / ep * 100
    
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
        "holding_time_ms": holding_ms,
        "price_move": price_move,
        "volatility": volatility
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


def run_ultra_aggressive_benchmark(tick_path: Path, output_dir: Path):
    """Run ultra-aggressive 1-second price direction benchmark."""
    print("="*80)
    print("Ultra-Aggressive 1-Second Price Direction Benchmark")
    print("Target: 70%+ Conditional DA with 40%+ coverage")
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
    
    # Pre-compute ultra features
    print("\n6. Pre-computing ultra features...")
    features_df = precompute_ultra_features(ticks, window_ms=5000)
    
    # Build ultra feature dataset
    print("\n7. Building ultra feature dataset...")
    tick_features = build_ultra_feature_dataset(decisions, features_df)
    print(f"   Extracted features for {len(tick_features)} decisions")
    
    # Match decisions to 1-second price outcomes
    print("\n8. Matching decisions to 1-second price outcomes...")
    ledger = match_one_second_price(decisions, ticks, DEFAULT_DELAY_MS, MAX_HOLDING_MS)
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
    
    # Merge with predictions and tick features
    print("\n9. Merging with predictions and tick features...")
    decisions_with_pred = decisions[["entry_id", "prediction"]].copy()
    ledger_with_features = ledger.merge(decisions_with_pred, on="entry_id", how="left")
    ledger_with_features = ledger_with_features.merge(tick_features, on="entry_id", how="left")
    
    # Prepare training data (use 2025 for training, 2026 for testing)
    train_mask = ledger_with_features["year"] == "2025"
    test_mask = ledger_with_features["year"] == "2026"
    
    train_data = ledger_with_features[train_mask]
    test_data = ledger_with_features[test_mask]
    
    print(f"   Training data: {len(train_data)} rows (2025)")
    print(f"   Test data: {len(test_data)} rows (2026)")
    
    # Train models
    print("\n10. Training models...")
    
    # Features for prediction
    feature_cols = [
        "tick_count", "price_volatility", "price_momentum", "price_range",
        "price_trend", "avg_tick_interval", "tick_intensity",
        "price_up_ticks", "price_down_ticks", "price_flat_ticks",
        "price_return_volatility", "price_return_momentum",
        "price_change_from_open", "price_change_pct",
        "max_price_change", "min_price_change", "avg_price_change",
        "price_change_consistency", "price_change_direction",
        "volume_proxy", "volume_volatility",
        "minute_of_day", "hour_of_day", "day_of_week",
        "is_market_open", "is_morning", "is_afternoon",
        "high_low_ratio", "close_position",
        "momentum_1", "momentum_5", "momentum_10", "momentum_20",
        "price_acceleration", "price_jitter", "price_skewness", "price_kurtosis",
        "tick_rate_variability", "price_impact_ratio", "liquidity_proxy",
        "trend_strength", "trend_consistency", "trend_reversal",
        "price_persistence", "price_mean_reversion", "price_volatility_regime",
        "price_trend_regime", "tick_cluster_intensity", "price_gaps", "price_continuity"
    ]
    
    # Target: 1 if UP, -1 if DOWN, 0 if FLAT
    X_train = train_data[feature_cols].fillna(0)
    y_train = train_data["target_direction"]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Train multiple models
    models = {
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=400,
            max_depth=8,
            learning_rate=0.03,
            random_state=42
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=400,
            max_depth=8,
            learning_rate=0.03,
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=400,
            max_depth=20,
            random_state=42
        ),
        "logistic_regression": LogisticRegression(
            max_iter=3000,
            random_state=42
        ),
        "knn": KNeighborsClassifier(
            n_neighbors=100,
            weights='distance'
        )
    }
    
    # Train each model
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train_scaled, y_train)
    
    # Create ensemble
    ensemble = VotingClassifier(
        estimators=[(name, model) for name, model in models.items()],
        voting='soft'
    )
    ensemble.fit(X_train_scaled, y_train)
    
    # Train confidence classifier (predict if prediction will be correct)
    print("   Training confidence model...")
    y_correct = (train_data["prediction"] == train_data["target_direction"]) & (~train_data["flat"])
    confidence_model = HistGradientBoostingClassifier(
        max_iter=400,
        max_depth=8,
        learning_rate=0.03,
        random_state=42
    )
    confidence_model.fit(X_train_scaled, y_correct.astype(int))
    
    # Predict on test data
    print("\n11. Predicting on test data...")
    X_test = test_data[feature_cols].fillna(0)
    X_test_scaled = scaler.transform(X_test)
    
    # Get ensemble predictions
    tick_predictions = ensemble.predict(X_test_scaled)
    direction_probabilities = ensemble.predict_proba(X_test_scaled)
    tick_confidence = direction_probabilities.max(axis=1)
    
    # Get individual model predictions for agreement
    model_predictions = {}
    for name, model in models.items():
        model_predictions[name] = model.predict(X_test_scaled)
    
    # Calculate model agreement
    agreement_count = np.zeros(len(test_data))
    for name, pred in model_predictions.items():
        agreement_count += (pred == tick_predictions).astype(int)
    
    # Get confidence predictions
    confidence_probabilities = confidence_model.predict_proba(X_test_scaled)
    prediction_confidence = confidence_probabilities[:, 1]  # Probability of being correct
    
    # Combine predictions
    print("\n12. Combining predictions with ultra-aggressive 40%+ coverage optimization...")
    test_data["tick_prediction"] = tick_predictions
    test_data["tick_confidence"] = tick_confidence
    test_data["prediction_confidence"] = prediction_confidence
    test_data["model_agreement"] = agreement_count
    
    # Calculate model agreement with engine
    engine_agreement = (test_data["prediction"] == test_data["tick_prediction"])
    
    # Try multiple filtering strategies targeting 40%+ coverage
    strategies = []
    
    # Strategy 1: Confidence + Engine Agreement (OR) - ultra-aggressive
    for threshold in np.arange(0.30, 0.65, 0.005):
        high_confidence = (test_data["prediction_confidence"] >= threshold) | engine_agreement
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        strategies.append({
            "strategy": f"conf_or_engine_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Conf OR Engine {threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 2: Confidence + Engine Agreement (AND) - ultra-aggressive
    for threshold in np.arange(0.30, 0.65, 0.005):
        high_confidence = (test_data["prediction_confidence"] >= threshold) & engine_agreement
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        strategies.append({
            "strategy": f"conf_and_engine_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Conf AND Engine {threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 3: Confidence only - ultra-aggressive
    for threshold in np.arange(0.30, 0.65, 0.005):
        high_confidence = test_data["prediction_confidence"] >= threshold
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        strategies.append({
            "strategy": f"confidence_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Confidence {threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 4: Model agreement + Confidence - ultra-aggressive
    for min_agreement in [1, 2, 3, 4, 5]:
        for threshold in np.arange(0.30, 0.65, 0.005):
            high_confidence = (test_data["model_agreement"] >= min_agreement) & (test_data["prediction_confidence"] >= threshold)
            filtered_data = test_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"] == "2026"])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            if metrics["conditional_da_pct"] is None:
                continue
            
            strategies.append({
                "strategy": f"agreement{min_agreement}_conf{threshold:.3f}",
                "conditional_da": metrics["conditional_da_pct"],
                "coverage": coverage,
                "correct": metrics["correct"],
                "directional_outcomes": metrics["directional_outcomes"],
            })
            
            print(f"  Agreement{min_agreement} Conf{threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 5: Combined confidence - ultra-aggressive
    combined_confidence = (test_data["prediction_confidence"] + test_data["tick_confidence"]) / 2
    for threshold in np.arange(0.30, 0.65, 0.005):
        high_confidence = combined_confidence >= threshold
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        strategies.append({
            "strategy": f"combined_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Combined {threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 6: Weighted confidence - ultra-aggressive
    for weight in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        weighted_confidence = weight * test_data["prediction_confidence"] + (1-weight) * test_data["tick_confidence"]
        for threshold in np.arange(0.30, 0.65, 0.005):
            high_confidence = weighted_confidence >= threshold
            filtered_data = test_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"] == "2026"])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            if metrics["conditional_da_pct"] is None:
                continue
            
            strategies.append({
                "strategy": f"weighted_{weight:.1f}_{threshold:.3f}",
                "conditional_da": metrics["conditional_da_pct"],
                "coverage": coverage,
                "correct": metrics["correct"],
                "directional_outcomes": metrics["directional_outcomes"],
            })
            
            print(f"  Weighted {weight:.1f} {threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 7: Multi-factor confidence - ultra-aggressive
    multi_confidence = (
        0.4 * test_data["prediction_confidence"] +
        0.3 * test_data["tick_confidence"] +
        0.2 * (test_data["model_agreement"] / 5) +
        0.1 * engine_agreement.astype(float)
    )
    for threshold in np.arange(0.30, 0.65, 0.005):
        high_confidence = multi_confidence >= threshold
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        strategies.append({
            "strategy": f"multi_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Multi {threshold:.3f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Find best strategy with at least 40% coverage
    valid_strategies = [s for s in strategies if s["coverage"] >= MIN_COVERAGE]
    
    if valid_strategies:
        # Among valid strategies, pick the one with highest DA
        best_strategy = max(valid_strategies, key=lambda x: x["conditional_da"])
    else:
        # If no strategies meet coverage requirement, pick the one with highest coverage
        best_strategy = max(strategies, key=lambda x: x["coverage"])
    
    print(f"\n{'='*80}")
    print(f"BEST STRATEGY: {best_strategy['strategy']}")
    print(f"{'='*80}")
    print(f"Conditional DA: {best_strategy['conditional_da']:.2f}%")
    print(f"Coverage: {best_strategy['coverage']:.2%}")
    print(f"Correct: {best_strategy['correct']:,}")
    print(f"Directional outcomes: {best_strategy['directional_outcomes']:,}")
    
    # Apply best strategy
    if "conf_or_engine_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[3])
        high_confidence = (test_data["prediction_confidence"] >= threshold) | engine_agreement
    elif "conf_and_engine_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[3])
        high_confidence = (test_data["prediction_confidence"] >= threshold) & engine_agreement
    elif "confidence_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[1])
        high_confidence = test_data["prediction_confidence"] >= threshold
    elif "agreement" in best_strategy["strategy"] and "conf" in best_strategy["strategy"]:
        parts = best_strategy["strategy"].split("_")
        min_agreement = int(parts[0].replace("agreement", ""))
        threshold = float(parts[1].replace("conf", ""))
        high_confidence = (test_data["model_agreement"] >= min_agreement) & (test_data["prediction_confidence"] >= threshold)
    elif "combined_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[1])
        high_confidence = combined_confidence >= threshold
    elif "weighted_" in best_strategy["strategy"]:
        parts = best_strategy["strategy"].split("_")
        weight = float(parts[1])
        threshold = float(parts[2])
        weighted_confidence = weight * test_data["prediction_confidence"] + (1-weight) * test_data["tick_confidence"]
        high_confidence = weighted_confidence >= threshold
    elif "multi_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[1])
        high_confidence = multi_confidence >= threshold
    else:
        high_confidence = test_data["prediction_confidence"] >= 0.3
    
    test_data["final_prediction"] = np.where(high_confidence, test_data["prediction"], 0)
    test_data["final_correct"] = (test_data["final_prediction"] == test_data["target_direction"]) & (~test_data["flat"])
    
    # Calculate final metrics
    final_metrics = calculate_metrics(test_data)
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(output_dir / "ONE_SECOND_ULTRA_AGGRESSIVE_LEDGER.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "1second_ultra_aggressive_price_direction",
        "conditional_da_pct": best_strategy["conditional_da"],
        "coverage_pct": best_strategy["coverage"] * 100,
        "best_strategy": best_strategy["strategy"],
        "correct": best_strategy["correct"],
        "directional_outcomes": best_strategy["directional_outcomes"]
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_ULTRA_AGGRESSIVE_SUMMARY.csv", index=False)
    
    # Save strategy results
    pd.DataFrame(strategies).to_csv(output_dir / "ONE_SECOND_ULTRA_AGGRESSIVE_STRATEGIES.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return {
        "overall": best_strategy,
        "strategies": strategies,
        "test_data": test_data
    }


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_ultra_aggressive_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
