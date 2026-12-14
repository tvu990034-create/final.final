"""
Pure 1-Second Prediction using Tick Data Only.

Directly predict 1-second market direction using tick data features,
without relying on the 5-minute engine.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path
import re
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, GradientBoostingRegressor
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


def create_1second_samples(ticks, window_ms=5000):
    """
    Create 1-second prediction samples from tick data.
    
    For each tick, we look at the next 1 second and predict the direction.
    """
    print("   Creating 1-second samples...")
    
    # Convert to numpy arrays
    timestamps = ticks["timestamp"].array.as_unit("ns").asi8
    prices = ticks["price"].to_numpy(float)
    
    # Create samples at 1-second intervals
    samples = []
    
    # Group by minute for efficiency
    tick_df = pd.DataFrame({
        "timestamp": timestamps,
        "price": prices
    })
    tick_df["minute"] = pd.to_datetime(tick_df["timestamp"], unit="ns", utc=True).dt.floor("1min")
    
    for minute, group in tick_df.groupby("minute"):
        if len(group) < 10:  # Need enough ticks
            continue
        
        group_timestamps = group["timestamp"].values
        group_prices = group["price"].values
        
        # Create samples every second within this minute
        minute_start = group_timestamps[0]
        minute_end = group_timestamps[-1]
        
        # Sample every second
        for t in range(0, int((minute_end - minute_start) / 1e9), 1):
            sample_time = minute_start + t * int(1e9)
            
            # Find tick at or after sample_time
            idx = np.searchsorted(group_timestamps, sample_time, side="left")
            if idx >= len(group_timestamps):
                continue
            
            # Get features from window before sample_time
            window_start = sample_time - window_ms * int(1e6)
            window_mask = (group_timestamps >= window_start) & (group_timestamps <= sample_time)
            window_ticks = group[window_mask]
            
            if len(window_ticks) < 5:
                continue
            
            # Compute features
            window_prices = window_ticks["price"].values
            window_timestamps = window_ticks["timestamp"].values
            
            price_changes = np.diff(window_prices)
            price_returns = np.diff(np.log(window_prices))
            
            features = {
                "timestamp": sample_time,
                "minute": minute,
                "tick_count": len(window_ticks),
                "price_volatility": np.std(price_changes) if len(price_changes) > 0 else 0,
                "price_momentum": np.mean(price_changes) if len(price_changes) > 0 else 0,
                "price_range": np.max(window_prices) - np.min(window_prices) if len(window_prices) > 0 else 0,
                "price_trend": window_prices[-1] - window_prices[0] if len(window_prices) > 1 else 0,
                "avg_tick_interval": np.mean(np.diff(window_timestamps)) / 1e6 if len(window_timestamps) > 1 else 0,
                "tick_intensity": len(window_ticks) / window_ms,
                "price_up_ticks": np.sum(price_changes > 0) if len(price_changes) > 0 else 0,
                "price_down_ticks": np.sum(price_changes < 0) if len(price_changes) > 0 else 0,
                "price_return_volatility": np.std(price_returns) if len(price_returns) > 0 else 0,
                "price_return_momentum": np.mean(price_returns) if len(price_returns) > 0 else 0,
            }
            
            # Get 1-second future price
            future_time = sample_time + int(1e9)  # 1 second later
            future_idx = np.searchsorted(group_timestamps, future_time, side="left")
            
            if future_idx < len(group_timestamps):
                future_price = group_prices[future_idx]
                current_price = group_prices[idx]
                
                # Calculate target direction
                target = np.sign(future_price - current_price)
                flat = target == 0
                
                features["target_direction"] = int(target)
                features["flat"] = flat
                features["current_price"] = current_price
                features["future_price"] = future_price
                features["price_move"] = future_price - current_price
                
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
        "price_return_momentum"
    ]
    
    # Split by time (train on 2025, test on 2026)
    samples_df["year"] = pd.to_datetime(samples_df["timestamp"], unit="ns", utc=True).dt.year
    train_data = samples_df[samples_df["year"] == 2025]
    test_data = samples_df[samples_df["year"] == 2026]
    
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


def run_pure_1second_benchmark(tick_path: Path, output_dir: Path):
    """Run pure 1-second prediction benchmark."""
    print("="*80)
    print("Pure 1-Second Prediction using Tick Data Only")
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
    
    # Create 1-second samples
    print("\n4. Creating 1-second samples...")
    samples_df = create_1second_samples(ticks, window_ms=5000)
    
    # Train model
    print("\n5. Training model...")
    test_data, model, scaler = train_1second_model(samples_df)
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(output_dir / "ONE_SECOND_DA_LEDGER_PURE.csv", index=False)
    
    # Save summary
    non_flat = test_data[test_data["target_direction"] != 0]
    conditional_da = (non_flat["correct"].sum() / len(non_flat)) * 100 if len(non_flat) > 0 else 0
    total_samples = len(test_data)
    directional_predictions = len(test_data[test_data["prediction"] != 0])
    coverage = (directional_predictions / total_samples) * 100 if total_samples > 0 else 0
    
    summary_df = pd.DataFrame([{
        "metric": "pure_1second",
        "conditional_da_pct": conditional_da,
        "coverage_pct": coverage,
        "total_samples": total_samples,
        "directional_predictions": directional_predictions,
        "non_flat_outcomes": len(non_flat),
        "correct": int(non_flat["correct"].sum())
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_DA_SUMMARY_PURE.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return {
        "conditional_da": conditional_da,
        "coverage": coverage,
        "test_data": test_data
    }


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_pure_1second_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
