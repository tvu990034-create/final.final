#!/usr/bin/env python3
"""
Multi-horizon prediction using OHLCV data for stability.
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


def load_ohlcv_data():
    """Load OHLCV data."""
    df = pd.read_csv("data/raw/VN30F1M_5m.csv")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    print(f"Loaded {len(df)} OHLCV candles")
    return df


def extract_ohlcv_features(df: pd.DataFrame, idx: int) -> Dict[str, float]:
    """Extract features from OHLCV data."""
    if idx < 20:  # Need enough history
        return {
            'price_change': 0, 'price_volatility': 0, 'volume_imbalance': 0,
            'momentum': 0, 'trend': 0, 'volatility': 0
        }
    
    # Get recent data
    recent = df.iloc[max(0, idx-20):idx+1]
    
    features = {}
    
    # Price features
    prices = recent['close'].values
    volumes = recent['volume'].values
    
    features['price_change'] = (prices[-1] - prices[-2]) / prices[-2] if prices[-2] > 0 else 0
    features['price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
    features['price_range'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
    
    # Volume features
    features['avg_volume'] = np.mean(volumes)
    features['volume_std'] = np.std(volumes)
    features['volume_trend'] = np.polyfit(range(len(volumes)), volumes, 1)[0] if len(volumes) >= 2 else 0
    
    # Momentum features
    if len(prices) >= 5:
        features['momentum_5'] = (prices[-1] - prices[-5]) / prices[-5] if prices[-5] > 0 else 0
    else:
        features['momentum_5'] = 0
        
    if len(prices) >= 10:
        features['momentum_10'] = (prices[-1] - prices[-10]) / prices[-10] if prices[-10] > 0 else 0
    else:
        features['momentum_10'] = 0
    
    # Trend features
    if len(prices) >= 20:
        # Linear regression slope
        x = np.arange(len(prices))
        slope = np.polyfit(x, prices, 1)[0]
        features['trend'] = slope / prices[-1] if prices[-1] > 0 else 0
    else:
        features['trend'] = 0
    
    # Volatility features
    returns = np.diff(prices) / prices[:-1]
    features['volatility'] = np.std(returns) if len(returns) > 0 else 0
    
    # Time features
    timestamp = df.iloc[idx]['timestamp']
    features['hour'] = timestamp.hour
    features['minute'] = timestamp.minute
    features['is_morning'] = 1 if timestamp.hour < 12 else 0
    features['is_afternoon'] = 1 if timestamp.hour >= 13 else 0
    
    return features


def build_ohlcv_dataset(df: pd.DataFrame, horizon_bars: int = 1) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build dataset for OHLCV prediction."""
    print(f"Building OHLCV dataset for {horizon_bars}-bar prediction...")
    
    features_list = []
    labels = []
    
    for idx in range(20, len(df) - horizon_bars):
        # Extract features
        features = extract_ohlcv_features(df, idx)
        features_list.append(features)
        
        # Get label
        current_price = df.iloc[idx]['close']
        future_price = df.iloc[idx + horizon_bars]['close']
        price_change = (future_price - current_price) / current_price
        
        if abs(price_change) < 0.001:  # 0.1% threshold
            label = 0
        elif price_change > 0:
            label = 1
        else:
            label = -1
        
        labels.append(label)
    
    features_df = pd.DataFrame(features_list)
    labels_array = np.array(labels)
    
    print(f"Built dataset with {len(features_df)} samples")
    print(f"Label distribution: UP={np.sum(labels_array == 1)}, DOWN={np.sum(labels_array == -1)}, FLAT={np.sum(labels_array == 0)}")
    
    return features_df, labels_array


def train_ohlcv_model(features_df: pd.DataFrame, labels: np.ndarray, horizon_bars: int):
    """Train model for OHLCV prediction."""
    # Remove FLAT samples
    features_df = features_df.fillna(0)
    directional_mask = labels != 0
    X = features_df[directional_mask]
    y = (labels[directional_mask] == 1).astype(int)
    
    print(f"\nDirectional samples: {len(X)}")
    print(f"UP: {np.sum(y == 1)}, DOWN: {np.sum(y == 0)}")
    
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
        print(f"  {name}: Mean CV DA = {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    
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
    print(f"FINAL RESULTS ({horizon_bars}-BAR PREDICTION)")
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
    print("OHLCV MULTI-HORIZON PREDICTION")
    print("=" * 80)
    
    # Load OHLCV data
    df = load_ohlcv_data()
    
    # Test different horizons
    horizons = [1, 2, 3, 5, 10]  # 5, 10, 15, 25, 50 minutes
    results = {}
    
    for horizon in horizons:
        print(f"\n{'='*80}")
        print(f"Testing {horizon}-bar prediction ({horizon*5} minutes)...")
        print(f"{'='*80}")
        
        features_df, labels = build_ohlcv_dataset(df, horizon_bars=horizon)
        
        if len(features_df) > 0:
            da = train_ohlcv_model(features_df, labels, horizon)
            results[horizon] = da
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    for horizon, da in results.items():
        print(f"{horizon}-bar ({horizon*5}min) DA: {da:.2%}")


if __name__ == "__main__":
    main()
