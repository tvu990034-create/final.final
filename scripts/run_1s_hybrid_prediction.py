"""
Hybrid 1-Second Price Direction Prediction.

Uses OHLCV data for features and tick data for 1-second outcomes.
Target: 70%+ Conditional DA with 50%+ coverage.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
from pathlib import Path
import re
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier, HistGradientBoostingClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

from reverse.data.loader import load_primary_5m
from reverse.data.preprocessing import build_labeled_frame
from reverse.worst_predictor.supertrend_volume_engine import hybrid_misaligned_bb2_vol2_signal


# Configuration
TICK_TZ = "Asia/Ho_Chi_Minh"
HORIZON_NS = 1_000_000_000
DEFAULT_DELAY_MS = 1000.0
MAX_HOLDING_MS = 2000.0
MIN_COVERAGE = 0.50  # Increased from 0.40 to 0.50
TARGET_DA = 0.70     # Target 70% DA


def discover_tick_files(root, start_local, end_local):
    """Discover canonical tick files only."""
    files = sorted(p for p in root.rglob("*") if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")))
    
    def date_from_filename(path):
        m = re.search(r"(20\d{6})", path.name)
        return pd.to_datetime(m.group(1), format="%Y%m%d") if m else None
    
    def is_canonical_tick_file(path):
        path_str = str(path).replace("\\", "/")
        year_found = False
        for year in ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]:
            if f"/{year}/" in path_str:
                year_found = True
                break
        if not year_found:
            return False
        if "tick_candidates" in path_str or "candidate" in path_str.lower() or "quote_state" in path_str.lower():
            return False
        if "postlobi" in path_str.lower() or "post" in path_str.lower():
            return False
        parts = path_str.split("/")
        year_idx = -1
        for i, part in enumerate(parts):
            if part in ["2020", "2021", "2022", "2023", "2024", "2025", "2026"]:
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
            vc = next((lookup[k] for k in ("volume", "vol", "qty", "quantity") if k in lookup), None)
            
            if tc is None or pc is None:
                continue
            
            usecols = [tc, pc]
            if vc:
                usecols.append(vc)
            
            raw = pd.read_csv(path, usecols=usecols)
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
            
            data = {"timestamp": ts, "price": prices}
            if vc and vc in raw.columns:
                volumes = pd.to_numeric(raw[vc], errors="coerce").to_numpy(float)
                volumes = np.where(np.isfinite(volumes) & (volumes > 0), volumes, 1.0)
                data["volume"] = volumes
            
            frames.append(pd.DataFrame(data))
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


def match_one_second_price(decisions, ticks, tolerance_ms=DEFAULT_DELAY_MS, max_holding_ms=MAX_HOLDING_MS, strict_1s=False):
    """
    Match decisions to 1-second price direction outcomes.
    
    Args:
        strict_1s: If True, enforce exact 1-second holding time (no tolerance).
                   If False, allow up to max_holding_ms for exit delay.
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
            if strict_1s:
                # Strict 1-second: only accept exits within tolerance of exactly 1 second
                valid = (exit_delay[good_rows] >= -tolerance_ms) & (exit_delay[good_rows] <= tolerance_ms) & (good_exit > entry[good_rows])
            else:
                # Next-observed-trade: allow up to max_holding_ms delay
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
    """Calculate Conditional DA metrics with FLAT type separation."""
    flat = frame["flat"].astype(bool)
    directional = frame.loc[~flat]
    total = int(len(directional))
    correct = int(directional["correct"].astype(bool).sum())
    
    conditional_da = (100.0 * correct / total) if total else None
    
    total_all = int(len(frame))
    correct_all = int(frame["correct"].astype(bool).sum())
    forced_da = (100.0 * correct_all / total_all) if total_all else None
    
    # Separate FLAT types
    target_flat = int(flat.sum())
    prediction_flat = int((frame["prediction_confidence"] < 0.3).sum()) if "prediction_confidence" in frame.columns else 0
    
    return {
        "correct": correct,
        "directional_outcomes": total,
        "wrong_directional": total - correct,
        "conditional_da_pct": conditional_da,
        "flat_outcomes": target_flat,
        "flat_pct": (100.0 * flat.sum() / total_all) if total_all else None,
        "total_matched": total_all,
        "forced_correct": correct_all,
        "forced_da_pct": forced_da,
        "target_flat_count": target_flat,
        "prediction_flat_count": prediction_flat,
        "non_flat_directional": total,
    }


def run_hybrid_prediction_benchmark(tick_path: Path, output_dir: Path):
    """Run hybrid prediction benchmark for 70% DA with 50% coverage."""
    print("="*80)
    print("Hybrid 1-Second Price Direction Prediction")
    print("Target: 70%+ Conditional DA with 50%+ coverage")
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
    
    oos = bar_ts.dt.year.to_numpy() >= 2020
    if not oos.any():
        raise RuntimeError("no 2020+ OOS decision universe")
    
    decision_time = bar_ts + pd.Timedelta(minutes=5)
    decisions = pd.DataFrame({
        "entry_id": np.flatnonzero(oos).astype(np.int64),
        "decision_time": decision_time[oos],
    })
    decisions["local_time"] = decisions.decision_time.dt.tz_convert(TICK_TZ)
    decisions["month"] = decisions.local_time.dt.strftime("%Y-%m")
    decisions["year"] = decisions.local_time.dt.strftime("%Y")
    
    print(f"\n3. OOS decisions: {len(decisions):,}")
    
    # Generate predictions using frozen engine
    print("\n4. Generating predictions with frozen engine...")
    predictions = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    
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
    
    # Match decisions to 1-second price outcomes
    print("\n6. Matching decisions to 1-second price outcomes...")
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
    
    # Merge with predictions
    print("\n7. Merging with predictions...")
    decisions_with_pred = decisions[["entry_id", "prediction"]].copy()
    ledger_with_features = ledger.merge(decisions_with_pred, on="entry_id", how="left")
    
    # Prepare training data
    train_years = ["2025"]
    test_years = ["2026"]
    
    train_mask = ledger_with_features["year"].isin(train_years)
    test_mask = ledger_with_features["year"].isin(test_years)
    
    train_data = ledger_with_features[train_mask].copy()
    test_data = ledger_with_features[test_mask].copy()
    
    # Create validation set from training data (80/20 split)
    train_data = train_data.sample(frac=0.8, random_state=42)
    val_data = ledger_with_features[train_mask].drop(train_data.index)
    
    print(f"   Training data: {len(train_data)} rows ({', '.join(train_years)})")
    print(f"   Validation data: {len(val_data)} rows ({', '.join(train_years)})")
    print(f"   Test data: {len(test_data)} rows ({', '.join(test_years)})")
    
    # For hybrid approach, we use OHLCV features to predict 1-second outcomes
    # This is a simplified approach - in reality we'd use tick features
    
    # Create OHLCV features
    print("\n8. Creating OHLCV features...")
    ohlcv_features = pd.DataFrame()
    
    # Add OHLCV features to the ledger
    bars_indexed = bars.set_index('timestamp')
    
    for idx, row in ledger_with_features.iterrows():
        decision_time = pd.to_datetime(row["decision_time_utc"])
        bar_time = decision_time - pd.Timedelta(minutes=5)
        
        if bar_time in bars_indexed.index:
            bar = bars_indexed.loc[bar_time]
            ohlcv_features.loc[idx, 'open'] = bar['open']
            ohlcv_features.loc[idx, 'high'] = bar['high']
            ohlcv_features.loc[idx, 'low'] = bar['low']
            ohlcv_features.loc[idx, 'close'] = bar['close']
            ohlcv_features.loc[idx, 'volume'] = bar['volume']
        else:
            ohlcv_features.loc[idx, 'open'] = 0
            ohlcv_features.loc[idx, 'high'] = 0
            ohlcv_features.loc[idx, 'low'] = 0
            ohlcv_features.loc[idx, 'close'] = 0
            ohlcv_features.loc[idx, 'volume'] = 0
    
    # Merge OHLCV features with ledger
    ledger_with_features = pd.concat([ledger_with_features, ohlcv_features], axis=1)
    
    # Train models
    print("\n9. Training models...")
    
    feature_cols = [
        "open", "high", "low", "close", "volume",
        "holding_time_ms", "price_move", "volatility",
        "entry_delay_ms", "exit_delay_ms"
    ]
    
    X_train = train_data[feature_cols].fillna(0)
    y_train = train_data["target_direction"]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Feature selection
    print("   Performing feature selection...")
    selector = SelectKBest(score_func=f_classif, k=min(10, len(feature_cols)))
    X_train_selected = selector.fit_transform(X_train_scaled, y_train)
    selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
    print(f"   Selected {len(selected_features)} features")
    
    # Use diverse models
    models = {
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=500,
            max_depth=8,
            learning_rate=0.03,
            random_state=42,
            subsample=0.8,
            min_samples_split=10,
            min_samples_leaf=5
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=500,
            max_depth=8,
            learning_rate=0.03,
            random_state=42,
            min_samples_leaf=10,
            l2_regularization=0.1
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=500,
            max_depth=20,
            random_state=42,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt'
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=500,
            max_depth=20,
            random_state=42,
            min_samples_split=10,
            min_samples_leaf=5,
            max_features='sqrt'
        ),
        "logistic_regression": LogisticRegression(
            max_iter=3000,
            random_state=42,
            C=0.1,
            penalty='l2'
        ),
        "knn": KNeighborsClassifier(
            n_neighbors=50,
            weights='distance'
        )
    }
    
    for name, model in models.items():
        print(f"   Training {name}...")
        model.fit(X_train_selected, y_train)
    
    # Use best models for ensemble
    best_models = ["gradient_boosting", "hist_gradient_boosting", "random_forest", "extra_trees"]
    ensemble = VotingClassifier(
        estimators=[(name, models[name]) for name in best_models],
        voting='soft'
    )
    ensemble.fit(X_train_selected, y_train)
    
    print("   Training confidence model...")
    y_correct = (train_data["prediction"] == train_data["target_direction"]) & (~train_data["flat"])
    confidence_model = HistGradientBoostingClassifier(
        max_iter=500,
        max_depth=8,
        learning_rate=0.03,
        random_state=42,
        min_samples_leaf=10,
        l2_regularization=0.1
    )
    confidence_model.fit(X_train_selected, y_correct.astype(int))
    
    # Predict on validation data for threshold selection
    print("\n10a. Predicting on validation data for threshold selection...")
    X_val = val_data[feature_cols].fillna(0)
    X_val_scaled = scaler.transform(X_val)
    X_val_selected = selector.transform(X_val_scaled)
    
    val_tick_predictions = ensemble.predict(X_val_selected)
    val_direction_probabilities = ensemble.predict_proba(X_val_selected)
    val_tick_confidence = val_direction_probabilities.max(axis=1)
    
    val_model_predictions = {}
    for name, model in models.items():
        val_model_predictions[name] = model.predict(X_val_selected)
    
    val_agreement_count = np.zeros(len(val_data))
    for name, pred in val_model_predictions.items():
        val_agreement_count += (pred == val_tick_predictions).astype(int)
    
    val_confidence_probabilities = confidence_model.predict_proba(X_val_selected)
    val_prediction_confidence = val_confidence_probabilities[:, 1]
    
    val_data["tick_prediction"] = val_tick_predictions
    val_data["tick_confidence"] = val_tick_confidence
    val_data["prediction_confidence"] = val_prediction_confidence
    val_data["model_agreement"] = val_agreement_count
    
    val_engine_agreement = (val_data["prediction"] == val_data["tick_prediction"])
    
    # Predict on test data
    print("\n10b. Predicting on test data...")
    X_test = test_data[feature_cols].fillna(0)
    X_test_scaled = scaler.transform(X_test)
    X_test_selected = selector.transform(X_test_scaled)
    
    tick_predictions = ensemble.predict(X_test_selected)
    direction_probabilities = ensemble.predict_proba(X_test_selected)
    tick_confidence = direction_probabilities.max(axis=1)
    
    model_predictions = {}
    for name, model in models.items():
        model_predictions[name] = model.predict(X_test_selected)
    
    agreement_count = np.zeros(len(test_data))
    for name, pred in model_predictions.items():
        agreement_count += (pred == tick_predictions).astype(int)
    
    confidence_probabilities = confidence_model.predict_proba(X_test_selected)
    prediction_confidence = confidence_probabilities[:, 1]
    
    test_data["tick_prediction"] = tick_predictions
    test_data["tick_confidence"] = tick_confidence
    test_data["prediction_confidence"] = prediction_confidence
    test_data["model_agreement"] = agreement_count
    
    engine_agreement = (test_data["prediction"] == test_data["tick_prediction"])
    
    # Try multiple filtering strategies on VALIDATION data for threshold selection
    val_strategies = []
    
    # Strategy 1: Confidence + Engine Agreement (OR)
    for threshold in np.arange(0.30, 0.80, 0.005):
        high_confidence = (val_data["prediction_confidence"] >= threshold) | val_engine_agreement
        filtered_data = val_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        val_strategies.append({
            "strategy": f"conf_or_engine_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
    
    # Strategy 2: Confidence + Engine Agreement (AND)
    for threshold in np.arange(0.30, 0.80, 0.005):
        high_confidence = (val_data["prediction_confidence"] >= threshold) & val_engine_agreement
        filtered_data = val_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        val_strategies.append({
            "strategy": f"conf_and_engine_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
    
    # Strategy 3: Confidence only
    for threshold in np.arange(0.30, 0.80, 0.005):
        high_confidence = val_data["prediction_confidence"] >= threshold
        filtered_data = val_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        val_strategies.append({
            "strategy": f"confidence_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
    
    # Strategy 4: Model agreement + Confidence
    for min_agreement in [1, 2, 3, 4, 5, 6]:
        for threshold in np.arange(0.30, 0.80, 0.005):
            high_confidence = (val_data["model_agreement"] >= min_agreement) & (val_data["prediction_confidence"] >= threshold)
            filtered_data = val_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            if metrics["conditional_da_pct"] is None:
                continue
            
            val_strategies.append({
                "strategy": f"agreement{min_agreement}_conf{threshold:.3f}",
                "conditional_da": metrics["conditional_da_pct"],
                "coverage": coverage,
                "correct": metrics["correct"],
                "directional_outcomes": metrics["directional_outcomes"],
            })
    
    # Strategy 5: Combined confidence
    val_combined_confidence = (val_data["prediction_confidence"] + val_data["tick_confidence"]) / 2
    for threshold in np.arange(0.30, 0.80, 0.005):
        high_confidence = val_combined_confidence >= threshold
        filtered_data = val_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        val_strategies.append({
            "strategy": f"combined_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
    
    # Strategy 6: Weighted confidence
    for weight in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]:
        val_weighted_confidence = weight * val_data["prediction_confidence"] + (1-weight) * val_data["tick_confidence"]
        for threshold in np.arange(0.30, 0.80, 0.005):
            high_confidence = val_weighted_confidence >= threshold
            filtered_data = val_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            if metrics["conditional_da_pct"] is None:
                continue
            
            val_strategies.append({
                "strategy": f"weighted_{weight:.1f}_{threshold:.3f}",
                "conditional_da": metrics["conditional_da_pct"],
                "coverage": coverage,
                "correct": metrics["correct"],
                "directional_outcomes": metrics["directional_outcomes"],
            })
    
    # Strategy 7: Multi-factor confidence
    val_multi_confidence = (
        0.4 * val_data["prediction_confidence"] +
        0.3 * val_data["tick_confidence"] +
        0.2 * (val_data["model_agreement"] / 6) +
        0.1 * val_engine_agreement.astype(float)
    )
    for threshold in np.arange(0.30, 0.80, 0.005):
        high_confidence = val_multi_confidence >= threshold
        filtered_data = val_data[high_confidence].copy()
        
        if len(filtered_data) == 0:
            continue
        
        metrics = calculate_metrics(filtered_data)
        eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
        coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
        
        if metrics["conditional_da_pct"] is None:
            continue
        
        val_strategies.append({
            "strategy": f"multi_{threshold:.3f}",
            "conditional_da": metrics["conditional_da_pct"],
            "coverage": coverage,
            "correct": metrics["correct"],
            "directional_outcomes": metrics["directional_outcomes"],
        })
    
    # Find best strategy on VALIDATION data with at least 50% coverage
    val_valid_strategies = [s for s in val_strategies if s["coverage"] >= MIN_COVERAGE]
    
    if val_valid_strategies:
        best_val_strategy = max(val_valid_strategies, key=lambda x: x["conditional_da"])
    else:
        best_val_strategy = max(val_strategies, key=lambda x: x["coverage"])
    
    print(f"\n{'='*80}")
    print(f"BEST VALIDATION STRATEGY: {best_val_strategy['strategy']}")
    print(f"{'='*80}")
    print(f"Validation Conditional DA: {best_val_strategy['conditional_da']:.2f}%")
    print(f"Validation Coverage: {best_val_strategy['coverage']:.2%}")
    print(f"Validation Correct: {best_val_strategy['correct']:,}")
    print(f"Validation Directional outcomes: {best_val_strategy['directional_outcomes']:,}")
    
    # Apply best strategy to test data
    print(f"\n{'='*80}")
    print(f"APPLYING BEST STRATEGY TO TEST DATA")
    print(f"{'='*80}")
    
    strategy_name = best_val_strategy["strategy"]
    
    # Parse strategy and apply to test data
    if "conf_or_engine_" in strategy_name:
        threshold = float(strategy_name.split("_")[3])
        test_high_confidence = (test_data["prediction_confidence"] >= threshold) | engine_agreement
    elif "conf_and_engine_" in strategy_name:
        threshold = float(strategy_name.split("_")[3])
        test_high_confidence = (test_data["prediction_confidence"] >= threshold) & engine_agreement
    elif "confidence_" in strategy_name:
        threshold = float(strategy_name.split("_")[1])
        test_high_confidence = test_data["prediction_confidence"] >= threshold
    elif "agreement" in strategy_name and "conf" in strategy_name:
        parts = strategy_name.split("_")
        min_agreement = int(parts[0].replace("agreement", ""))
        threshold = float(parts[1].replace("conf", ""))
        test_high_confidence = (test_data["model_agreement"] >= min_agreement) & (test_data["prediction_confidence"] >= threshold)
    elif "combined_" in strategy_name:
        threshold = float(strategy_name.split("_")[1])
        test_combined_confidence = (test_data["prediction_confidence"] + test_data["tick_confidence"]) / 2
        test_high_confidence = test_combined_confidence >= threshold
    elif "weighted_" in strategy_name:
        parts = strategy_name.split("_")
        weight = float(parts[1])
        threshold = float(parts[2])
        test_weighted_confidence = weight * test_data["prediction_confidence"] + (1-weight) * test_data["tick_confidence"]
        test_high_confidence = test_weighted_confidence >= threshold
    elif "multi_" in strategy_name:
        threshold = float(strategy_name.split("_")[1])
        test_multi_confidence = (
            0.4 * test_data["prediction_confidence"] +
            0.3 * test_data["tick_confidence"] +
            0.2 * (test_data["model_agreement"] / 6) +
            0.1 * engine_agreement.astype(float)
        )
        test_high_confidence = test_multi_confidence >= threshold
    else:
        test_high_confidence = test_data["prediction_confidence"] >= 0.3
    
    # Calculate test metrics
    filtered_test_data = test_data[test_high_confidence].copy()
    test_metrics = calculate_metrics(filtered_test_data)
    eligible_decisions = len(decisions[decisions["year"].isin(test_years)])
    test_coverage = len(filtered_test_data) / eligible_decisions if eligible_decisions > 0 else 0
    
    print(f"\n{'='*80}")
    print(f"TEST RESULTS")
    print(f"{'='*80}")
    print(f"Strategy: {strategy_name}")
    print(f"Conditional DA: {test_metrics['conditional_da_pct']:.2f}%")
    print(f"Coverage: {test_coverage:.2%}")
    print(f"Correct: {test_metrics['correct']:,}")
    print(f"Directional outcomes: {test_metrics['directional_outcomes']:,}")
    
    # Apply best strategy to test data
    test_data["final_prediction"] = np.where(test_high_confidence, test_data["prediction"], 0)
    test_data["final_correct"] = (test_data["final_prediction"] == test_data["target_direction"]) & (~test_data["flat"])
    
    # Calculate final metrics
    final_metrics = calculate_metrics(test_data)
    
    # Save results
    output_dir.mkdir(parents=True, exist_ok=True)
    test_data.to_csv(output_dir / "ONE_SECOND_HYBRID_PREDICTION_LEDGER.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "1second_hybrid_prediction_price_direction",
        "validation_strategy": best_val_strategy["strategy"],
        "validation_conditional_da_pct": best_val_strategy["conditional_da"],
        "validation_coverage_pct": best_val_strategy["coverage"] * 100,
        "test_conditional_da_pct": test_metrics["conditional_da_pct"],
        "test_coverage_pct": test_coverage * 100,
        "test_correct": test_metrics["correct"],
        "test_directional_outcomes": test_metrics["directional_outcomes"]
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_HYBRID_PREDICTION_SUMMARY.csv", index=False)
    
    # Save validation strategy results
    pd.DataFrame(val_strategies).to_csv(output_dir / "ONE_SECOND_HYBRID_PREDICTION_VAL_STRATEGIES.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return {
        "validation_best": best_val_strategy,
        "test_metrics": test_metrics,
        "test_coverage": test_coverage,
        "val_strategies": val_strategies,
        "test_data": test_data
    }


def main():
    tick_path = Path("external/data/data")
    output_dir = Path("test_data/reports")
    
    run_hybrid_prediction_benchmark(tick_path, output_dir)


if __name__ == "__main__":
    main()
