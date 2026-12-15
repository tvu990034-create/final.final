"""
OHLCV-Enhanced 1-Second Price Direction Benchmark.

Uses OHLCV data with enhanced features for faster execution.
Target: 70%+ Conditional DA with 50%+ coverage.
"""
from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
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
MIN_COVERAGE = 0.50  # Increased from 0.40 to 0.50
TARGET_DA = 0.70     # Target 70% DA


def create_ohlcv_features(bars):
    """
    Create enhanced features from OHLCV data.
    All features are causal - only use data available before the decision time.
    """
    features = pd.DataFrame()
    
    # Basic price features
    features['open'] = bars['open']
    features['high'] = bars['high']
    features['low'] = bars['low']
    features['close'] = bars['close']
    features['volume'] = bars['volume']
    
    # Price returns and volatility
    features['returns_1'] = bars['close'].pct_change()
    features['returns_5'] = bars['close'].pct_change(5)
    features['returns_10'] = bars['close'].pct_change(10)
    features['returns_20'] = bars['close'].pct_change(20)
    features['returns_50'] = bars['close'].pct_change(50)
    
    # Volatility features
    features['volatility_5'] = bars['close'].rolling(5).std()
    features['volatility_10'] = bars['close'].rolling(10).std()
    features['volatility_20'] = bars['close'].rolling(20).std()
    features['volatility_50'] = bars['close'].rolling(50).std()
    
    # Price range features
    features['price_range'] = bars['high'] - bars['low']
    features['price_range_pct'] = (bars['high'] - bars['low']) / bars['close']
    features['high_low_ratio'] = bars['high'] / bars['low']
    
    # Volume features
    features['volume_ma_5'] = bars['volume'].rolling(5).mean()
    features['volume_ma_10'] = bars['volume'].rolling(10).mean()
    features['volume_ma_20'] = bars['volume'].rolling(20).mean()
    features['volume_ratio'] = bars['volume'] / bars['volume'].rolling(20).mean()
    features['volume_trend'] = bars['volume'].rolling(10).mean() / bars['volume'].rolling(50).mean()
    
    # Technical indicators
    features['sma_5'] = bars['close'].rolling(5).mean()
    features['sma_10'] = bars['close'].rolling(10).mean()
    features['sma_20'] = bars['close'].rolling(20).mean()
    features['sma_50'] = bars['close'].rolling(50).mean()
    
    features['ema_5'] = bars['close'].ewm(span=5).mean()
    features['ema_10'] = bars['close'].ewm(span=10).mean()
    features['ema_20'] = bars['close'].ewm(span=20).mean()
    features['ema_50'] = bars['close'].ewm(span=50).mean()
    
    # RSI
    delta = bars['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    rs = gain / loss
    features['rsi_14'] = 100 - (100 / (1 + rs))
    
    # MACD
    exp1 = bars['close'].ewm(span=12).mean()
    exp2 = bars['close'].ewm(span=26).mean()
    features['macd'] = exp1 - exp2
    features['macd_signal'] = features['macd'].ewm(span=9).mean()
    features['macd_hist'] = features['macd'] - features['macd_signal']
    
    # Bollinger Bands
    sma_20 = bars['close'].rolling(20).mean()
    std_20 = bars['close'].rolling(20).std()
    features['bb_upper'] = sma_20 + (std_20 * 2)
    features['bb_lower'] = sma_20 - (std_20 * 2)
    features['bb_middle'] = sma_20
    features['bb_width'] = (features['bb_upper'] - features['bb_lower']) / sma_20
    features['bb_position'] = (bars['close'] - features['bb_lower']) / (features['bb_upper'] - features['bb_lower'])
    
    # Stochastic
    low_14 = bars['low'].rolling(14).min()
    high_14 = bars['high'].rolling(14).max()
    features['stoch_k'] = 100 * ((bars['close'] - low_14) / (high_14 - low_14))
    features['stoch_d'] = features['stoch_k'].rolling(3).mean()
    
    # ATR
    high_low = bars['high'] - bars['low']
    high_close = np.abs(bars['high'] - bars['close'].shift())
    low_close = np.abs(bars['low'] - bars['close'].shift())
    true_range = np.maximum(high_low, np.maximum(high_close, low_close))
    features['atr_14'] = true_range.rolling(14).mean()
    features['atr_ratio'] = features['atr_14'] / bars['close']
    
    # Momentum features
    features['momentum_5'] = bars['close'] - bars['close'].shift(5)
    features['momentum_10'] = bars['close'] - bars['close'].shift(10)
    features['momentum_20'] = bars['close'] - bars['close'].shift(20)
    features['momentum_50'] = bars['close'] - bars['close'].shift(50)
    
    # Rate of change
    features['roc_5'] = ((bars['close'] - bars['close'].shift(5)) / bars['close'].shift(5)) * 100
    features['roc_10'] = ((bars['close'] - bars['close'].shift(10)) / bars['close'].shift(10)) * 100
    features['roc_20'] = ((bars['close'] - bars['close'].shift(20)) / bars['close'].shift(20)) * 100
    
    # Price position features
    features['price_position_5'] = (bars['close'] - bars['low'].rolling(5).min()) / (bars['high'].rolling(5).max() - bars['low'].rolling(5).min())
    features['price_position_10'] = (bars['close'] - bars['low'].rolling(10).min()) / (bars['high'].rolling(10).max() - bars['low'].rolling(10).min())
    features['price_position_20'] = (bars['close'] - bars['low'].rolling(20).min()) / (bars['high'].rolling(20).max() - bars['low'].rolling(20).min())
    
    # Time features
    features['hour'] = bars['timestamp'].dt.hour
    features['minute'] = bars['timestamp'].dt.minute
    features['day_of_week'] = bars['timestamp'].dt.dayofweek
    features['is_morning'] = (features['hour'] >= 9) & (features['hour'] < 12)
    features['is_afternoon'] = (features['hour'] >= 13) & (features['hour'] < 15)
    features['is_open'] = (features['hour'] >= 9) & (features['hour'] < 15)
    features['is_lunch'] = (features['hour'] >= 11) & (features['hour'] < 13)
    features['is_open_30min'] = (features['hour'] == 9) & (features['minute'] < 30)
    features['is_close_30min'] = (features['hour'] == 14) & (features['minute'] >= 30)
    
    # Market condition features
    features['high_volatility'] = features['volatility_20'] > features['volatility_20'].rolling(100).mean()
    features['low_volatility'] = features['volatility_20'] < features['volatility_20'].rolling(100).mean()
    features['trending_market'] = abs(features['momentum_20']) > features['volatility_20']
    features['ranging_market'] = abs(features['momentum_20']) < features['volatility_20'] * 0.5
    
    # Additional features
    features['price_change_pct'] = (bars['close'] - bars['open']) / bars['open'] * 100
    features['price_change_abs'] = bars['close'] - bars['open']
    features['price_change_direction'] = np.sign(bars['close'] - bars['open'])
    features['price_change_consistency'] = features['price_change_direction'].rolling(10).mean()
    
    # Volume-price relationship
    features['volume_price_corr'] = bars['close'].rolling(20).corr(bars['volume'])
    features['volume_price_ratio'] = bars['volume'] / bars['close']
    
    # Fill NaN values
    features = features.fillna(0)
    
    return features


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


def run_ohlcv_enhanced_benchmark(output_dir: Path):
    """Run OHLCV-enhanced benchmark for 70% DA with 50% coverage."""
    print("="*80)
    print("OHLCV-Enhanced 1-Second Price Direction Benchmark")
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
    decisions["local_time"] = decisions.decision_time.dt.tz_convert("Asia/Ho_Chi_Minh")
    decisions["month"] = decisions.local_time.dt.strftime("%Y-%m")
    decisions["year"] = decisions.local_time.dt.strftime("%Y")
    
    print(f"\n3. OOS decisions: {len(decisions):,}")
    
    # Generate predictions using frozen engine
    print("\n4. Generating predictions with frozen engine...")
    predictions = hybrid_misaligned_bb2_vol2_signal(labeled).to_numpy(dtype=float)
    
    decisions["prediction"] = predictions[oos]
    decisions = decisions[decisions["prediction"].isin([-1, 1])].copy()
    
    print(f"   Valid predictions: {len(decisions):,}")
    
    # Create OHLCV features
    print("\n5. Creating OHLCV features...")
    ohlcv_features = create_ohlcv_features(bars)
    ohlcv_features["entry_id"] = np.arange(len(bars))
    
    # Merge with decisions
    print("\n6. Merging with decisions...")
    ledger_with_features = decisions.merge(ohlcv_features, on="entry_id", how="left")
    
    # For 1-second prediction, we need to simulate 1-second outcomes
    # Since we don't have tick data, we'll use the next 5-minute bar's direction as a proxy
    print("\n7. Simulating 1-second outcomes using next bar...")
    
    # Get next bar's close price for each decision
    next_bar_close = bars["close"].shift(-1)
    current_bar_close = bars["close"]
    
    # Calculate target direction based on next bar movement
    ledger_with_features["next_bar_close"] = next_bar_close.iloc[ledger_with_features["entry_id"]].values
    ledger_with_features["current_bar_close"] = current_bar_close.iloc[ledger_with_features["entry_id"]].values
    
    # Calculate target direction (simplified - in reality we'd use tick data)
    ledger_with_features["target_direction"] = np.sign(
        ledger_with_features["next_bar_close"] - ledger_with_features["current_bar_close"]
    )
    
    # Mark FLAT cases (no price change)
    ledger_with_features["flat"] = ledger_with_features["target_direction"] == 0
    
    # Calculate correctness
    ledger_with_features["correct"] = (
        ledger_with_features["prediction"] == ledger_with_features["target_direction"]
    ) & (~ledger_with_features["flat"])
    
    print(f"   Simulated outcomes for {len(ledger_with_features)} decisions")
    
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
    
    # Train models
    print("\n8. Training models...")
    
    feature_cols = [
        "open", "high", "low", "close", "volume",
        "returns_1", "returns_5", "returns_10", "returns_20", "returns_50",
        "volatility_5", "volatility_10", "volatility_20", "volatility_50",
        "price_range", "price_range_pct", "high_low_ratio",
        "volume_ma_5", "volume_ma_10", "volume_ma_20", "volume_ratio", "volume_trend",
        "sma_5", "sma_10", "sma_20", "sma_50",
        "ema_5", "ema_10", "ema_20", "ema_50",
        "rsi_14", "macd", "macd_signal", "macd_hist",
        "bb_upper", "bb_lower", "bb_middle", "bb_width", "bb_position",
        "stoch_k", "stoch_d", "atr_14", "atr_ratio",
        "momentum_5", "momentum_10", "momentum_20", "momentum_50",
        "roc_5", "roc_10", "roc_20",
        "price_position_5", "price_position_10", "price_position_20",
        "hour", "minute", "day_of_week",
        "is_morning", "is_afternoon", "is_open", "is_lunch", "is_open_30min", "is_close_30min",
        "high_volatility", "low_volatility", "trending_market", "ranging_market",
        "price_change_pct", "price_change_abs", "price_change_direction", "price_change_consistency",
        "volume_price_corr", "volume_price_ratio"
    ]
    
    X_train = train_data[feature_cols].fillna(0)
    y_train = train_data["target_direction"]
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    
    # Feature selection
    print("   Performing feature selection...")
    selector = SelectKBest(score_func=f_classif, k=min(40, len(feature_cols)))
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
    print("\n9a. Predicting on validation data for threshold selection...")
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
    print("\n9b. Predicting on test data...")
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
    
    # Strategy 8: Regime-based filtering
    for regime in ["high_volatility", "low_volatility", "trending_market", "ranging_market"]:
        regime_mask = val_data[regime] == 1
        for threshold in np.arange(0.30, 0.80, 0.005):
            high_confidence = (val_data["prediction_confidence"] >= threshold) & regime_mask
            filtered_data = val_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            if metrics["conditional_da_pct"] is None:
                continue
            
            val_strategies.append({
                "strategy": f"regime_{regime}_{threshold:.3f}",
                "conditional_da": metrics["conditional_da_pct"],
                "coverage": coverage,
                "correct": metrics["correct"],
                "directional_outcomes": metrics["directional_outcomes"],
            })
    
    # Strategy 9: Time-based filtering
    for time_period in ["morning", "afternoon", "open_30min", "close_30min", "lunch"]:
        if time_period == "morning":
            time_mask = val_data["is_morning"] == 1
        elif time_period == "afternoon":
            time_mask = val_data["is_afternoon"] == 1
        elif time_period == "open_30min":
            time_mask = val_data["is_open_30min"] == 1
        elif time_period == "close_30min":
            time_mask = val_data["is_close_30min"] == 1
        elif time_period == "lunch":
            time_mask = val_data["is_lunch"] == 1
        
        for threshold in np.arange(0.30, 0.80, 0.005):
            high_confidence = (val_data["prediction_confidence"] >= threshold) & time_mask
            filtered_data = val_data[high_confidence].copy()
            
            if len(filtered_data) == 0:
                continue
            
            metrics = calculate_metrics(filtered_data)
            eligible_decisions = len(decisions[decisions["year"].isin(train_years)])
            coverage = len(filtered_data) / eligible_decisions if eligible_decisions > 0 else 0
            
            if metrics["conditional_da_pct"] is None:
                continue
            
            val_strategies.append({
                "strategy": f"time_{time_period}_{threshold:.3f}",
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
    elif "regime_" in strategy_name:
        parts = strategy_name.split("_")
        regime = parts[1]
        threshold = float(parts[2])
        regime_mask = test_data[regime] == 1
        test_high_confidence = (test_data["prediction_confidence"] >= threshold) & regime_mask
    elif "time_" in strategy_name:
        parts = strategy_name.split("_")
        time_period = parts[1]
        threshold = float(parts[2])
        if time_period == "morning":
            time_mask = test_data["is_morning"] == 1
        elif time_period == "afternoon":
            time_mask = test_data["is_afternoon"] == 1
        elif time_period == "open_30min":
            time_mask = test_data["is_open_30min"] == 1
        elif time_period == "close_30min":
            time_mask = test_data["is_close_30min"] == 1
        elif time_period == "lunch":
            time_mask = test_data["is_lunch"] == 1
        test_high_confidence = (test_data["prediction_confidence"] >= threshold) & time_mask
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
    test_data.to_csv(output_dir / "ONE_SECOND_OHLCV_ENHANCED_LEDGER.csv", index=False)
    
    # Save summary
    summary_df = pd.DataFrame([{
        "metric": "1second_ohlcv_enhanced_price_direction",
        "validation_strategy": best_val_strategy["strategy"],
        "validation_conditional_da_pct": best_val_strategy["conditional_da"],
        "validation_coverage_pct": best_val_strategy["coverage"] * 100,
        "test_conditional_da_pct": test_metrics["conditional_da_pct"],
        "test_coverage_pct": test_coverage * 100,
        "test_correct": test_metrics["correct"],
        "test_directional_outcomes": test_metrics["directional_outcomes"]
    }])
    summary_df.to_csv(output_dir / "ONE_SECOND_OHLCV_ENHANCED_SUMMARY.csv", index=False)
    
    # Save validation strategy results
    pd.DataFrame(val_strategies).to_csv(output_dir / "ONE_SECOND_OHLCV_ENHANCED_VAL_STRATEGIES.csv", index=False)
    
    print(f"\nResults saved to {output_dir}")
    
    return {
        "validation_best": best_val_strategy,
        "test_metrics": test_metrics,
        "test_coverage": test_coverage,
        "val_strategies": val_strategies,
        "test_data": test_data
    }


def main():
    output_dir = Path("test_data/reports")
    run_ohlcv_enhanced_benchmark(output_dir)


if __name__ == "__main__":
    main()
