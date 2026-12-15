#!/usr/bin/env python3
"""
Meta-labeling approach: predict when the engine is correct.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from reverse.worst_predictor.supertrend_volume_engine import supertrend_volume_z3_signal
    ENGINE_AVAILABLE = True
except ImportError:
    ENGINE_AVAILABLE = False
    print("Engine not available")


def load_ohlcv_data():
    """Load OHLCV data for engine."""
    df = pd.read_csv("data/raw/VN30F1M_5m.csv")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    print(f"Loaded {len(df)} OHLCV candles")
    return df


def load_tick_data():
    """Load tick data for features."""
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files = manifest[manifest['year'] == 2025].head(30)
    
    print(f"Loading {len(files)} tick files...")
    
    for idx, row in files.iterrows():
        file_path = Path(f"external/data/data/2025/{row['filename']}")
        if not file_path.exists():
            continue
            
        try:
            df = pd.read_csv(file_path, compression='gzip')
            df['timestamp'] = pd.to_datetime(df['DateTime'])
            df['price'] = pd.to_numeric(df['Price'], errors='coerce')
            df['volume'] = pd.to_numeric(df['Volume'], errors='coerce')
            df['side'] = df['MarketOrderType'].map({'B': 1, 'S': -1}).fillna(0)
            
            df = df.dropna(subset=['timestamp', 'price'])
            df = df[df['price'] > 0]
            all_data.append(df[['timestamp', 'price', 'volume', 'side']])
            
        except Exception as e:
            continue
    
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values('timestamp').reset_index(drop=True)
        print(f"Loaded {len(combined):,} ticks")
        return combined
    else:
        return pd.DataFrame()


def get_engine_predictions(ohlcv_df: pd.DataFrame) -> pd.Series:
    """Get engine predictions."""
    if not ENGINE_AVAILABLE:
        print("Engine not available")
        return pd.Series()
        
    try:
        predictions = supertrend_volume_z3_signal(ohlcv_df)
        print(f"Got {len(predictions)} engine predictions")
        return predictions
    except Exception as e:
        print(f"Error getting engine predictions: {e}")
        return pd.Series()


def extract_tick_features(ticks_df: pd.DataFrame, decision_time: pd.Timestamp) -> Dict[str, float]:
    """Extract tick features for meta-labeling."""
    # Use 10-second window
    window_start = decision_time - timedelta(seconds=10)
    window_ticks = ticks_df[
        (ticks_df['timestamp'] >= window_start) & 
        (ticks_df['timestamp'] <= decision_time)
    ]
    
    if len(window_ticks) < 3:
        return {
            'price_change': 0, 'price_volatility': 0, 'volume_imbalance': 0,
            'tick_count': 0, 'avg_volume': 0, 'momentum': 0
        }
    
    prices = window_ticks['price'].values
    volumes = window_ticks['volume'].values
    sides = window_ticks['side'].values
    
    features = {}
    
    # Price features
    features['price_change'] = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
    features['price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
    features['price_range'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
    
    # Volume features
    features['avg_volume'] = np.mean(volumes)
    features['volume_std'] = np.std(volumes)
    features['total_volume'] = np.sum(volumes)
    
    # Order flow features
    buy_volume = np.sum(volumes[sides == 1])
    sell_volume = np.sum(volumes[sides == -1])
    total_volume = buy_volume + sell_volume
    features['volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
    features['buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
    
    # Tick features
    features['tick_count'] = len(window_ticks)
    features['tick_frequency'] = len(window_ticks) / 10.0
    
    # Momentum
    if len(prices) >= 5:
        features['momentum'] = (prices[-1] - prices[-5]) / prices[-5] if prices[-5] > 0 else 0
    else:
        features['momentum'] = 0
    
    return features


def build_meta_dataset(ohlcv_df: pd.DataFrame, ticks_df: pd.DataFrame, engine_predictions: pd.Series) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build dataset for meta-labeling."""
    print("Building meta-labeling dataset...")
    
    features_list = []
    labels = []
    engine_preds = []
    
    # For each OHLCV candle, check if engine prediction was correct
    for idx, row in ohlcv_df.iterrows():
        decision_time = row['timestamp']
        engine_pred = engine_predictions.iloc[idx] if idx < len(engine_predictions) else 0
        
        if engine_pred == 0:
            continue
        
        # Get tick features at decision time
        tick_features = extract_tick_features(ticks_df, decision_time)
        
        # Add engine prediction as feature
        tick_features['engine_pred'] = engine_pred
        
        # Get actual outcome (1-second price change)
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(decision_time))
        future_time = decision_time + timedelta(seconds=1)
        future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
        
        if current_idx < len(ticks_df) and future_idx < len(ticks_df):
            current_price = ticks_df.iloc[current_idx]['price']
            future_price = ticks_df.iloc[future_idx]['price']
            price_change = (future_price - current_price) / current_price
            
            if abs(price_change) < 0.0001:
                actual_direction = 0
            elif price_change > 0:
                actual_direction = 1
            else:
                actual_direction = -1
            
            # Label: 1 if engine prediction was correct, 0 otherwise
            if actual_direction != 0:
                label = 1 if engine_pred == actual_direction else 0
            else:
                label = 0  # FLAT outcome
        else:
            continue
        
        features_list.append(tick_features)
        labels.append(label)
        engine_preds.append(engine_pred)
    
    features_df = pd.DataFrame(features_list)
    labels_array = np.array(labels)
    engine_preds_array = np.array(engine_preds)
    
    print(f"Built dataset with {len(features_df)} samples")
    print(f"Label distribution: Correct={np.sum(labels_array == 1)}, Incorrect={np.sum(labels_array == 0)}")
    print(f"Engine prediction distribution: UP={np.sum(engine_preds_array == 1)}, DOWN={np.sum(engine_preds_array == -1)}")
    
    return features_df, labels_array, engine_preds_array


def train_meta_model(features_df: pd.DataFrame, labels: np.ndarray, engine_preds: np.ndarray):
    """Train meta-model to predict when engine is correct."""
    # Remove samples with no engine prediction
    valid_mask = engine_preds != 0
    X = features_df[valid_mask]
    y = labels[valid_mask]
    engine_preds_valid = engine_preds[valid_mask]
    
    print(f"\nValid samples: {len(X)}")
    print(f"Correct: {np.sum(y == 1)}, Incorrect: {np.sum(y == 0)}")
    
    if len(X) < 100:
        print("Insufficient data")
        return
        
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Time series cross-validation
    tscv = TimeSeriesSplit(n_splits=5)
    
    models = {
        'rf': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=5, min_samples_split=10),
        'gb': GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=3, min_samples_split=10)
    }
    
    print("\nCross-validation results:")
    cv_results = {}
    
    for name, model in models.items():
        scores = []
        for train_idx, val_idx in tscv.split(X_scaled):
            X_train, X_val = X_scaled[train_idx], X_scaled[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]
            
            try:
                model.fit(X_train, y_train)
                val_pred = model.predict(X_val)
                val_acc = accuracy_score(y_val, val_pred)
                scores.append(val_acc)
            except Exception as e:
                scores.append(0)
        
        cv_results[name] = scores
        print(f"  {name}: Mean CV accuracy = {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    
    # Select best model
    best_model_name = max(cv_results.keys(), key=lambda k: np.mean(cv_results[k]))
    best_model = models[best_model_name]
    
    print(f"\nBest model: {best_model_name}")
    
    # Final train/test split
    n_samples = len(X)
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)
    
    X_train = X_scaled[:train_size]
    y_train = y[:train_size]
    X_val = X_scaled[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X_scaled[train_size+val_size:]
    y_test = y[train_size+val_size:]
    
    best_model.fit(X_train, y_train)
    
    # Validation predictions
    val_proba = best_model.predict_proba(X_val)[:, 1]
    
    # Optimize threshold on validation
    best_threshold = 0.5
    best_da = 0
    
    for threshold in np.arange(0.3, 0.8, 0.05):
        val_pred = (val_proba >= threshold).astype(int)
        correct = np.sum(val_pred == y_val)
        total = len(y_val)
        da = correct / total if total > 0 else 0
        
        if da > best_da:
            best_da = da
            best_threshold = threshold
    
    print(f"Best threshold: {best_threshold:.3f}")
    print(f"Validation DA: {best_da:.2%}")
    
    # Test predictions
    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= best_threshold).astype(int)
    correct = np.sum(test_pred == y_test)
    total = len(y_test)
    test_da = correct / total if total > 0 else 0
    
    print(f"\n{'='*80}")
    print("FINAL RESULTS (META-LABELING)")
    print(f"{'='*80}")
    print(f"Test DA: {test_da:.2%}")
    print(f"Coverage: 100.00%")
    print(f"Correct: {correct}")
    print(f"Total: {total}")
    print(f"Threshold: {best_threshold:.3f}")
    print(f"Model: {best_model_name}")
    
    return test_da


def main():
    """Main function."""
    print("=" * 80)
    print("META-LABELING APPROACH")
    print("=" * 80)
    
    # Load data
    ohlcv_df = load_ohlcv_data()
    ticks_df = load_tick_data()
    
    if ticks_df.empty:
        print("No tick data loaded")
        return
        
    # Get engine predictions
    engine_predictions = get_engine_predictions(ohlcv_df)
    
    if engine_predictions.empty:
        print("No engine predictions")
        return
        
    # Build meta dataset
    features_df, labels, engine_preds = build_meta_dataset(ohlcv_df, ticks_df, engine_predictions)
    
    # Train meta model
    train_meta_model(features_df, labels, engine_preds)


if __name__ == "__main__":
    main()
