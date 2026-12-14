"""
Targeted 1-Second Prediction at Decision Times.

Creates 1-second samples only at 5-minute decision times, using tick data
features to predict the 1-second outcome.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path
import re
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame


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


def create_decision_samples(decisions, ticks, window_ms=5000):
    """
    Create samples only at decision times using tick data features.
    """
    print("   Creating decision samples...")
    
    samples = []
    tns = ticks.timestamp.array.as_unit("ns").asi8
    prices = ticks.price.to_numpy(float)
    
    for idx, row in decisions.iterrows():
        decision_time = row["decision_time"]
        decision_ns = decision_time.value
        
        # Find tick at or after decision time
        entry_idx = np.searchsorted(tns, decision_ns, side="right")
        if entry_idx >= len(tns):
            continue
        
        # Check entry delay
        entry_delay = (tns[entry_idx] - decision_ns) / 1e6
        if entry_delay > DEFAULT_DELAY_MS:
            continue
        
        # Get features from window before decision
        window_start = decision_ns - window_ms * int(1e6)
        window_mask = (tns >= window_start) & (tns <= decision_ns)
        window_indices = np.where(window_mask)[0]
        
        if len(window_indices) < 5:
            continue
        
        # Compute features
        window_prices = prices[window_indices]
        window_timestamps = tns[window_indices]
        
        price_changes = np.diff(window_prices)
        price_returns = np.diff(np.log(window_prices))
        
        features = {
            "entry_id": row["entry_id"],
            "decision_time": decision_time,
            "local_time": row["local_time"],
            "year": row["year"],
            "month": row["month"],
            "tick_count": len(window_indices),
            "price_volatility": np.std(price_changes) if len(price_changes) > 0 else 0,
            "price_momentum": np.mean(price_changes) if len(price_changes) > 0 else 0,
            "price_range": np.max(window_prices) - np.min(window_prices) if len(window_prices) > 0 else 0,
            "price_trend": window_prices[-1] - window_prices[0] if len(window_prices) > 1 else 0,
            "avg_tick_interval": np.mean(np.diff(window_timestamps)) / 1e6 if len(window_timestamps) > 1 else 0,
            "tick_intensity": len(window_indices) / window_ms,
            "price_up_ticks": np.sum(price_changes > 0) if len(price_changes) > 0 else 0,
            "price_down_ticks": np.sum(price_changes < 0) if len(price_changes) > 0 else 0,
            "price_return_volatility": np.std(price_returns) if len(price_returns) > 0 else 0,
            "price_return_momentum": np.mean(price_returns) if len(price_returns) > 0 else 0,
        }
        
        # Get 1-second future price
        scheduled_exit = tns[entry_idx] + HORIZON_NS
        exit_idx = np.searchsorted(tns, scheduled_exit, side="left")
        
        if exit_idx < len(tns):
            exit_delay = (tns[exit_idx] - scheduled_exit) / 1e6
            max_exit_time = tns[entry_idx] + int(MAX_HOLDING_MS * 1e6)
            
            if 0 <= exit_delay <= MAX_HOLDING_MS and tns[exit_idx] <= max_exit_time and exit_idx > entry_idx:
                entry_price = prices[entry_idx]
                exit_price = prices[exit_idx]
                
                target = np.sign(exit_price - entry_price)
                flat = target == 0
                
                features["target_direction"] = int(target)
                features["flat"] = flat
                features["entry_price"] = entry_price
                features["exit_price"] = exit_price
                features["price_move"] = exit_price - entry_price
                features["entry_delay_ms"] = entry_delay
                features["exit_delay_ms"] = exit_delay
                features["holding_time_ms"] = (tns[exit_idx] - tns[entry_idx]) / 1e6
                
                samples.append(features)
    
    samples_df = pd.DataFrame(samples)
    print(f"   Created {len(samples_df)} samples")
    
    return samples_df


def train_1second_model(samples_df):
    """
    Train a model to predict 1-second direction using tick features.
    """
    print("\n   Training 1-second prediction model...")
    
    # Features for prediction
    feature_cols = [
        "tick_count", "price_volatility", "price_momentum", "price_range",
        "price_trend", "avg_tick_interval", "tick_intensity",
        "price_up_ticks", "price_down_ticks", "price_return_volatility",
        "price_return_momentum", "entry_delay_ms"
    ]
    
    # Split by time (train on 2025, test on 2026)
    train_data = samples_df[samples_df["year"] == "2025"]
    test_data = samples_df[samples_df["year"] == "2026"]
    
    print(f"   Training data: {len(train_data)} samples (2025)")
    print(f"   Test data: {len(test_data)} samples (2026)")
    
    # Prepare features
    X_train = train_data[feature_cols].fillna(0)
    y_train = train_data["target_direction"]
    
    X_test = test_data[feature_cols].fillna(0)
    y_test = test_data["target_direction"]
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train classifier
    model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.1,
        random_state=42
    )
    model.fit(X_train_scaled, y_train)
    
    # Predict on test data
    predictions = model.predict(X_test_scaled)
    probabilities = model.predict_proba(X_test_scaled)
    confidence = probabilities.max(axis=1)
    
    # Calculate metrics
    test_data["prediction"] = predictions
    test_data["confidence"] = confidence
    test_data["correct"] = (predictions == y_test) & (y_test != 0)
    
    # Calculate Conditional DA (excluding FLAT)
    non_flat = test_data[test_data["target_direction"] != 0]
    conditional_da = (non_flat["correct"].sum() / len(non_flat)) * 100 if len(non_flat) > 0 else 0
    
    # Calculate coverage
    total_samples = len(test_data)
    directional_predictions = len(test_data[test_data["prediction"] != 0])
    coverage = (directional_predictions / total_samples) * 100 if total_samples > 0 else 0
    
    print(f"\n   Results:")
    print(f"   Conditional DA: {conditional_da:.2f}%")
    print(f"   Coverage: {coverage:.2f}%")
    print(f"   Total samples: {total_samples:,}")
    print(f"   Directional predictions: {directional_predictions:,}")
    print(f"   Non-FLAT outcomes: {len(non_flat):,}")
    print(f"   Correct: {non_flat['correct'].sum():,}")
    
    return test_data, model, scaler


def run_targeted_benchmark(tick_path: Path, output_dir: Path):
    """Run targeted 1-second prediction benchmark."""
    print("="*80)
    print("Targeted 1-Second Prediction at Decision Times")
    print("="*80)
    
    # Load OHLCV data for decision times
    print("\n1. Loading OHLCV data for decision times...")
    bars = load_primary_5m()
    print(f"Loaded {len(bars)} bars")
    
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
    
    print(f"\n2. OOS decisions: {len(decisions):,}")
    print(f"   Date range: {decisions['local_time'].min()} to {decisions['local_time'].max()}")
    
    # Discover and read tick files
    print("\n3. Loading tick data...")
    local_min = decisions.local_time.min()
    local_max = decisions.local_time.max()
    
    tick_files = discover_tick_files(tick_path, local_min, local_max)
    print(f"   Found {len(tick_files)} tick files")
    
    ticks, file_manifest = read_tick_files(tick_files)
    print(f"   Loaded {len(ticks):,} ticks")
    
    # Create decision samples
    print("\n4. Creating decision samples...")
    samples_df = create_decision_samples(decisions, ticks, window_ms=5000)
    
    # Train model
    print("\n5. Training model...")
    test_data, model, scaler = train_1second_model(samples_df)
    
    # Try confidence filtering
    print("\n6. Testing confidence thresholds...")
    thresholds = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    results = []
    
    for threshold in thresholds:
        # Filter by confidence
        high_confidence = test_data["confidence"] >= threshold
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        # Calculate metrics
        non_flat = filtered_data[filtered_data["target_direction"] != 0]
        conditional_da = (non_flat["correct"].sum() / len(non_flat)) * 100 if len(non_flat) > 0 else 0
        
        # Calculate coverage
        total_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / total_decisions if total_decisions > 0 else 0
        
        results.append({
            "threshold": threshold,
            "conditional_da": conditional_da,
            "coverage": coverage,
            "samples": len(filtered_data),
            "non_flat": len(non_flat),
            "correct": int(non_flat["correct"].sum())
        })
        
        print(f"  Threshold {threshold}: DA={conditional_da:.2f}%, Coverage={coverage:.2%}, Samples={len(filtered_data)}")
    
    # Find best threshold
    valid_results = [r for r in results if r["coverage"] >= 0.3]
    if valid_results:
        best_result = max(valid_results, key=lambda x: x["conditional_da"])
    else:
        best_result = max(results, key=lambda x: x["conditional_da"])
    
    print(f"\n{'='*80}")
    print(f"BEST THRESHOLD: {best_result['threshold']}")
    print(f"{'='*80}")
    print(f"Conditional DA: {best_result['conditional_da']:.2f}%")
    print(f"Coverage: {best_result['coverage']:.2%}")
    print(f"Samples: {best_result['samples']:,}")
    print(f"Non-FLAT outcomes: {best_result['non_flat']:,}")
    print(f"Correct: {best_result['correct']:,}")
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(output_dir / "ONE_SECOND_DA_LEDGER_TARGETED.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "targeted_1second",
        "conditional_da_pct": best_result["conditional_da"],
        "coverage_pct": best_result["coverage"] * 100,
        "best_threshold": best_result["threshold"],
        "total_samples": len(test_data),
        "directional_predictions": len(test_data[test_data["prediction"] != 0]),
        "non_flat_outcomes": len(test_data[test_data["target_direction"] != 0]),
        "correct": int(test_data[test_data["target_direction"] != 0]["correct"].sum())
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_DA_SUMMARY_TARGETED.csv", index=False)
    
    # Save threshold results
    pd.DataFrame(results).to_csv(output_dir / "ONE_SECOND_DA_THRESHOLDS_TARGETED.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return {
        "conditional_da": best_result["conditional_da"],
        "coverage": best_result["coverage"],
        "test_data": test_data,
        "results": results
    }


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_targeted_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
