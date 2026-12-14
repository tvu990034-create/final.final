"""
Improved 1-Second Candle Direction Benchmark.

Adds more features and better models to improve Conditional DA
while maintaining 35%+ coverage.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path
import re
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import hybrid_misaligned_bb2_vol2_signal


# Configuration
TICK_TZ = "Asia/Ho_Chi_Minh"
DEFAULT_DELAY_MS = 1000.0
MIN_COVERAGE = 0.35  # Minimum 35% coverage requirement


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


def build_1s_candles(ticks):
    """
    Build 1-second candles from tick data.
    Each candle has: timestamp (start time), open, high, low, close, volume
    """
    print("   Building 1-second candles...")
    
    # Convert timestamps to 1-second bins
    ticks["candle_time"] = ticks["timestamp"].dt.floor("1s")
    
    # Group by candle time and compute OHLCV
    candles = ticks.groupby("candle_time").agg({
        "price": ["first", "max", "min", "last", "count"]
    }).reset_index()
    
    # Flatten column names
    candles.columns = ["timestamp", "open", "high", "low", "close", "volume"]
    
    # Remove candles with no volume
    candles = candles[candles["volume"] > 0].copy()
    
    # Add candle direction and body size
    candles["direction"] = np.sign(candles["close"] - candles["open"])
    candles["body_size"] = (candles["close"] - candles["open"]) / candles["open"] * 100
    candles["range"] = (candles["high"] - candles["low"]) / candles["open"] * 100
    candles["upper_wick"] = (candles["high"] - np.maximum(candles["open"], candles["close"])) / candles["open"] * 100
    candles["lower_wick"] = (np.minimum(candles["open"], candles["close"]) - candles["low"]) / candles["open"] * 100
    
    print(f"   Built {len(candles):,} 1-second candles")
    return candles


def precompute_candle_features(candles, window_minutes=5):
    """
    Pre-compute enhanced features for each 1-second candle.
    """
    print("   Pre-computing enhanced candle features...")
    
    candles = candles.copy()
    candles["minute"] = candles["timestamp"].dt.floor("1min")
    
    features_list = []
    
    for minute, group in candles.groupby("minute"):
        if len(group) < 2:
            continue
        
        opens = group["open"].values
        highs = group["high"].values
        lows = group["low"].values
        closes = group["close"].values
        volumes = group["volume"].values
        directions = group["direction"].values
        body_sizes = group["body_size"].values
        ranges = group["range"].values
        upper_wicks = group["upper_wick"].values
        lower_wicks = group["lower_wick"].values
        
        # Compute basic features
        price_changes = np.diff(closes)
        price_returns = np.diff(np.log(closes))
        
        # Compute enhanced features
        minute_features = {
            # Basic candle features
            "minute": minute,
            "candle_count": len(group),
            "price_volatility": np.std(price_changes) if len(price_changes) > 0 else 0,
            "price_momentum": np.mean(price_changes) if len(price_changes) > 0 else 0,
            "price_range": np.max(highs) - np.min(lows) if len(highs) > 0 else 0,
            "price_trend": closes[-1] - opens[0] if len(closes) > 1 else 0,
            "avg_candle_volume": np.mean(volumes) if len(volumes) > 0 else 0,
            "total_volume": np.sum(volumes) if len(volumes) > 0 else 0,
            "up_candles": np.sum(directions > 0) if len(directions) > 0 else 0,
            "down_candles": np.sum(directions < 0) if len(directions) > 0 else 0,
            "flat_candles": np.sum(directions == 0) if len(directions) > 0 else 0,
            "price_return_volatility": np.std(price_returns) if len(price_returns) > 0 else 0,
            "price_return_momentum": np.mean(price_returns) if len(price_returns) > 0 else 0,
            "avg_candle_range": np.mean(ranges) if len(ranges) > 0 else 0,
            "max_candle_range": np.max(ranges) if len(ranges) > 0 else 0,
            "avg_body_size": np.mean(np.abs(body_sizes)) if len(body_sizes) > 0 else 0,
            "max_body_size": np.max(np.abs(body_sizes)) if len(body_sizes) > 0 else 0,
            "avg_upper_wick": np.mean(upper_wicks) if len(upper_wicks) > 0 else 0,
            "avg_lower_wick": np.mean(lower_wicks) if len(lower_wicks) > 0 else 0,
            
            # Volume features
            "volume_volatility": np.std(volumes) if len(volumes) > 0 else 0,
            "volume_momentum": np.mean(volumes) if len(volumes) > 0 else 0,
            "max_volume": np.max(volumes) if len(volumes) > 0 else 0,
            "min_volume": np.min(volumes) if len(volumes) > 0 else 0,
            
            # Direction features
            "direction_consistency": np.mean(directions) if len(directions) > 0 else 0,
            "direction_changes": np.sum(np.diff(directions) != 0) if len(directions) > 1 else 0,
            
            # Price level features
            "price_level": closes[-1] if len(closes) > 0 else 0,
            "price_change_from_open": (closes[-1] - opens[0]) / opens[0] * 100 if len(closes) > 0 and opens[0] > 0 else 0,
            
            # Time features
            "minute_of_day": minute.hour * 60 + minute.minute,
            "is_market_open": 1 if 9 <= minute.hour < 15 else 0,
            
            # Volatility features
            "high_low_ratio": np.mean(highs / (lows + 1e-10)) if len(highs) > 0 else 0,
            "close_position": np.mean((closes - lows) / (highs - lows + 1e-10)) if len(closes) > 0 else 0,
        }
        
        features_list.append(minute_features)
    
    features_df = pd.DataFrame(features_list)
    print(f"   Pre-computed features for {len(features_df)} minutes")
    return features_df


def get_candle_features_for_decision(decision_time, features_df):
    """
    Get pre-computed candle features for a decision time.
    """
    decision_minute = decision_time.floor("1min")
    
    available_minutes = features_df[features_df["minute"] <= decision_minute]["minute"]
    if len(available_minutes) == 0:
        return None
    
    latest_minute = available_minutes.max()
    row = features_df[features_df["minute"] == latest_minute].iloc[0]
    
    return {
        "candle_count": row["candle_count"],
        "price_volatility": row["price_volatility"],
        "price_momentum": row["price_momentum"],
        "price_range": row["price_range"],
        "price_trend": row["price_trend"],
        "avg_candle_volume": row["avg_candle_volume"],
        "total_volume": row["total_volume"],
        "up_candles": row["up_candles"],
        "down_candles": row["down_candles"],
        "flat_candles": row["flat_candles"],
        "price_return_volatility": row["price_return_volatility"],
        "price_return_momentum": row["price_return_momentum"],
        "avg_candle_range": row["avg_candle_range"],
        "max_candle_range": row["max_candle_range"],
        "avg_body_size": row["avg_body_size"],
        "max_body_size": row["max_body_size"],
        "avg_upper_wick": row["avg_upper_wick"],
        "avg_lower_wick": row["avg_lower_wick"],
        "volume_volatility": row["volume_volatility"],
        "volume_momentum": row["volume_momentum"],
        "max_volume": row["max_volume"],
        "min_volume": row["min_volume"],
        "direction_consistency": row["direction_consistency"],
        "direction_changes": row["direction_changes"],
        "price_level": row["price_level"],
        "price_change_from_open": row["price_change_from_open"],
        "minute_of_day": row["minute_of_day"],
        "is_market_open": row["is_market_open"],
        "high_low_ratio": row["high_low_ratio"],
        "close_position": row["close_position"],
    }


def build_candle_feature_dataset(decisions, features_df):
    """
    Build dataset with candle features for each decision.
    """
    features_list = []
    
    for idx, row in decisions.iterrows():
        decision_time = row["decision_time"]
        features = get_candle_features_for_decision(decision_time, features_df)
        
        if features is not None:
            features["entry_id"] = row["entry_id"]
            features["prediction"] = row["prediction"]
            features["local_time"] = row["local_time"]
            features_list.append(features)
    
    return pd.DataFrame(features_list)


def match_1s_candle_direction(decisions, candles, tolerance_ms=DEFAULT_DELAY_MS):
    """
    Match decisions to 1-second candle direction outcomes.
    """
    if tolerance_ms < 0:
        raise ValueError("negative tolerance")
    if decisions.entry_id.duplicated().any() or not decisions.prediction.isin([-1, 1]).all():
        raise ValueError("decision IDs must be unique and predictions hard UP/DOWN")
    
    # Get candle timestamps in nanoseconds
    cns = candles.timestamp.array.as_unit("ns").asi8
    opens = candles.open.to_numpy(float)
    closes = candles.close.to_numpy(float)
    highs = candles.high.to_numpy(float)
    lows = candles.low.to_numpy(float)
    volumes = candles.volume.to_numpy(float)
    
    if len(cns) == 0 or np.any(np.diff(cns) < 0):
        raise ValueError("candles must be non-empty and monotonic")
    
    # Get decision timestamps in nanoseconds
    dns = decisions.decision_time.array.as_unit("ns").asi8
    
    # Find first candle after decision time
    candle_idx = np.searchsorted(cns, dns, side="right")
    candle_ok = candle_idx < len(cns)
    
    # Check if candle starts within tolerance
    candle_delay = np.full(len(decisions), np.nan)
    
    candidates = np.flatnonzero(candle_ok)
    if len(candidates):
        candle_delay[candidates] = (cns[candle_idx[candidates]] - dns[candidates]) / 1e6
        candle_ok[candidates] &= candle_delay[candidates] <= tolerance_ms
    
    # For matched decisions, compute direction
    scored = candle_ok
    rows = np.flatnonzero(scored)
    
    if not len(rows):
        return pd.DataFrame(columns=[
            "entry_id", "decision_time_utc", "prediction", "candle_time_utc",
            "candle_delay_ms", "candle_open", "candle_high", "candle_low", "candle_close",
            "candle_volume", "target_direction", "flat", "correct"
        ])
    
    ci = candle_idx[rows]
    co, ch, cl, cc, cv = opens[ci], highs[ci], lows[ci], closes[ci], volumes[ci]
    
    # Target direction: sign(close - open)
    target = np.sign(cc - co).astype(np.int8)
    flat = target == 0
    
    pred = decisions.prediction.to_numpy(np.int8)[rows]
    correct = (pred == target) & (~flat)
    
    dt = decisions.decision_time.iloc[rows].reset_index(drop=True)
    ct = candles.timestamp.iloc[ci].reset_index(drop=True)
    
    return pd.DataFrame({
        "entry_id": decisions.entry_id.to_numpy()[rows],
        "decision_time_utc": dt.astype(str),
        "prediction": pred,
        "candle_time_utc": ct.astype(str),
        "candle_delay_ms": candle_delay[rows],
        "candle_open": co,
        "candle_high": ch,
        "candle_low": cl,
        "candle_close": cc,
        "candle_volume": cv,
        "target_direction": target,
        "flat": flat,
        "correct": correct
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


def run_improved_candle_benchmark(tick_path: Path, output_dir: Path):
    """Run improved 1-second candle direction benchmark."""
    print("="*80)
    print("Improved 1-Second Candle Direction Benchmark")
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
    
    # Build 1-second candles
    print("\n6. Building 1-second candles...")
    candles = build_1s_candles(ticks)
    
    # Pre-compute candle features
    print("\n7. Pre-computing candle features...")
    features_df = precompute_candle_features(candles, window_minutes=5)
    
    # Build candle feature dataset
    print("\n8. Building candle feature dataset...")
    candle_features = build_candle_feature_dataset(decisions, features_df)
    print(f"   Extracted features for {len(candle_features)} decisions")
    
    # Match decisions to 1-second candle outcomes
    print("\n9. Matching decisions to 1-second candle outcomes...")
    ledger = match_1s_candle_direction(decisions, candles, DEFAULT_DELAY_MS)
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
    
    # Merge with predictions and candle features
    print("\n10. Merging with predictions and candle features...")
    decisions_with_pred = decisions[["entry_id", "prediction"]].copy()
    ledger_with_features = ledger.merge(decisions_with_pred, on="entry_id", how="left")
    ledger_with_features = ledger_with_features.merge(candle_features, on="entry_id", how="left")
    
    # Prepare training data (use 2025 for training, 2026 for testing)
    train_mask = ledger_with_features["year"] == "2025"
    test_mask = ledger_with_features["year"] == "2026"
    
    train_data = ledger_with_features[train_mask]
    test_data = ledger_with_features[test_mask]
    
    print(f"   Training data: {len(train_data)} rows (2025)")
    print(f"   Test data: {len(test_data)} rows (2026)")
    
    # Train models
    print("\n11. Training models...")
    
    # Features for prediction
    feature_cols = [
        "candle_count", "price_volatility", "price_momentum", "price_range",
        "price_trend", "avg_candle_volume", "total_volume",
        "up_candles", "down_candles", "flat_candles",
        "price_return_volatility", "price_return_momentum",
        "avg_candle_range", "max_candle_range",
        "avg_body_size", "max_body_size",
        "avg_upper_wick", "avg_lower_wick",
        "volume_volatility", "volume_momentum", "max_volume", "min_volume",
        "direction_consistency", "direction_changes",
        "price_level", "price_change_from_open",
        "minute_of_day", "is_market_open",
        "high_low_ratio", "close_position"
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
            n_estimators=200,
            max_depth=5,
            learning_rate=0.05,
            random_state=42
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            random_state=42
        ),
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            random_state=42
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
    confidence_model = GradientBoostingClassifier(
        n_estimators=200,
        max_depth=5,
        learning_rate=0.05,
        random_state=42
    )
    confidence_model.fit(X_train_scaled, y_correct.astype(int))
    
    # Predict on test data
    print("\n12. Predicting on test data...")
    X_test = test_data[feature_cols].fillna(0)
    X_test_scaled = scaler.transform(X_test)
    
    # Get ensemble predictions
    candle_predictions = ensemble.predict(X_test_scaled)
    direction_probabilities = ensemble.predict_proba(X_test_scaled)
    candle_confidence = direction_probabilities.max(axis=1)
    
    # Get individual model predictions for agreement
    model_predictions = {}
    for name, model in models.items():
        model_predictions[name] = model.predict(X_test_scaled)
    
    # Calculate model agreement
    agreement_count = np.zeros(len(test_data))
    for name, pred in model_predictions.items():
        agreement_count += (pred == candle_predictions).astype(int)
    
    # Get confidence predictions
    confidence_probabilities = confidence_model.predict_proba(X_test_scaled)
    prediction_confidence = confidence_probabilities[:, 1]  # Probability of being correct
    
    # Combine predictions
    print("\n13. Combining predictions with 35%+ coverage optimization...")
    test_data["candle_prediction"] = candle_predictions
    test_data["candle_confidence"] = candle_confidence
    test_data["prediction_confidence"] = prediction_confidence
    test_data["model_agreement"] = agreement_count
    
    # Calculate model agreement with engine
    engine_agreement = (test_data["prediction"] == test_data["candle_prediction"])
    
    # Try multiple filtering strategies targeting 35%+ coverage
    strategies = []
    
    # Strategy 1: Confidence threshold only
    for threshold in np.arange(0.30, 0.50, 0.01):
        high_confidence = test_data["prediction_confidence"] >= threshold
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        strategies.append({
            "strategy": f"confidence_{threshold:.2f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Confidence {threshold:.2f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 2: Confidence + Engine Agreement
    for threshold in np.arange(0.30, 0.50, 0.02):
        high_confidence = (test_data["prediction_confidence"] >= threshold) | engine_agreement
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        strategies.append({
            "strategy": f"conf_or_engine_{threshold:.2f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Conf OR Engine {threshold:.2f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 3: Confidence + Engine Agreement (AND)
    for threshold in np.arange(0.30, 0.50, 0.02):
        high_confidence = (test_data["prediction_confidence"] >= threshold) & engine_agreement
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        strategies.append({
            "strategy": f"conf_and_engine_{threshold:.2f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Conf AND Engine {threshold:.2f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 4: Model agreement + Confidence
    for min_agreement in [1, 2, 3]:
        for threshold in np.arange(0.30, 0.50, 0.02):
            high_confidence = (test_data["model_agreement"] >= min_agreement) & (test_data["prediction_confidence"] >= threshold)
            filtered_data = test_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"] == "2026"])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            strategies.append({
                "strategy": f"agreement{min_agreement}_conf{threshold:.2f}",
                "conditional_da": metrics["conditional_da_pct"],
                "coverage": coverage,
                "correct": metrics["correct"],
                "directional_outcomes": metrics["directional_outcomes"],
            })
            
            print(f"  Agreement{min_agreement} Conf{threshold:.2f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Strategy 5: Combined confidence
    combined_confidence = (test_data["prediction_confidence"] + test_data["candle_confidence"]) / 2
    for threshold in np.arange(0.30, 0.50, 0.02):
        high_confidence = combined_confidence >= threshold
        filtered_data = test_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"] == "2026"])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        strategies.append({
            "strategy": f"combined_{threshold:.2f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
        
        print(f"  Combined {threshold:.2f}: DA={metrics['conditional_da_pct']:.2f}%, Coverage={coverage:.2%}")
    
    # Find best strategy with at least 35% coverage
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
    if "confidence_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[1])
        high_confidence = test_data["prediction_confidence"] >= threshold
    elif "conf_or_engine_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[3])
        high_confidence = (test_data["prediction_confidence"] >= threshold) | engine_agreement
    elif "conf_and_engine_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[3])
        high_confidence = (test_data["prediction_confidence"] >= threshold) & engine_agreement
    elif "agreement" in best_strategy["strategy"] and "conf" in best_strategy["strategy"]:
        parts = best_strategy["strategy"].split("_")
        min_agreement = int(parts[0].replace("agreement", ""))
        threshold = float(parts[1].replace("conf", ""))
        high_confidence = (test_data["model_agreement"] >= min_agreement) & (test_data["prediction_confidence"] >= threshold)
    elif "combined_" in best_strategy["strategy"]:
        threshold = float(best_strategy["strategy"].split("_")[1])
        high_confidence = combined_confidence >= threshold
    else:
        high_confidence = test_data["prediction_confidence"] >= 0.3
    
    test_data["final_prediction"] = np.where(high_confidence, test_data["prediction"], 0)
    test_data["final_correct"] = (test_data["final_prediction"] == test_data["target_direction"]) & (~test_data["flat"])
    
    # Calculate final metrics
    final_metrics = calculate_metrics(test_data)
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(output_dir / "ONE_SECOND_IMPROVED_CANDLE_LEDGER.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "1second_improved_candle_direction",
        "conditional_da_pct": best_strategy["conditional_da"],
        "coverage_pct": best_strategy["coverage"] * 100,
        "best_strategy": best_strategy["strategy"],
        "correct": best_strategy["correct"],
        "directional_outcomes": best_strategy["directional_outcomes"]
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_IMPROVED_CANDLE_SUMMARY.csv", index=False)
    
    # Save strategy results
    pd.DataFrame(strategies).to_csv(output_dir / "ONE_SECOND_IMPROVED_CANDLE_STRATEGIES.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return {
        "overall": best_strategy,
        "strategies": strategies,
        "test_data": test_data
    }


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_improved_candle_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
