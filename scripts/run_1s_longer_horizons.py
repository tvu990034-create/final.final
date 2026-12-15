#!/usr/bin/env python3
"""
Longer horizon prediction (5s, 10s, 30s) which may be more predictable.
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


def load_data():
    """Load tick data."""
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files = manifest[manifest['year'] == 2025].head(50)
    
    print(f"Loading {len(files)} files...")
    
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


def extract_features(ticks_df: pd.DataFrame, decision_time: pd.Timestamp, window_seconds: int = 30) -> Dict[str, float]:
    """Extract features for longer horizons."""
    window_start = decision_time - timedelta(seconds=window_seconds)
    window_ticks = ticks_df[
        (ticks_df['timestamp'] >= window_start) & 
        (ticks_df['timestamp'] <= decision_time)
    ]
    
    if len(window_ticks) < 3:
        return {
            'price_change': 0, 'price_volatility': 0, 'volume_imbalance': 0,
            'tick_count': 0, 'avg_volume': 0, 'momentum': 0, 'price_range': 0,
            'trend_strength': 0, 'volume_trend': 0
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
    features['tick_frequency'] = len(window_ticks) / window_seconds
    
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
        x = np.arange(len(prices))
        slope = np.polyfit(x, prices, 1)[0]
        features['trend_strength'] = slope / prices[-1] if prices[-1] > 0 else 0
    else:
        features['trend_strength'] = 0
    
    # Volume trend
    if len(volumes) >= 10:
        x = np.arange(len(volumes))
        slope = np.polyfit(x, volumes, 1)[0]
        features['volume_trend'] = slope / np.mean(volumes) if np.mean(volumes) > 0 else 0
    else:
        features['volume_trend'] = 0
    
    # Time features
    features['hour'] = decision_time.hour
    features['is_morning'] = 1 if decision_time.hour < 12 else 0
    features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
    
    return features


def build_dataset(ticks_df: pd.DataFrame, horizon_seconds: int, sample_interval: int = 10, max_samples: int = 10000) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build dataset for prediction."""
    print(f"Building dataset for {horizon_seconds}-second prediction...")
    
    features_list = []
    labels = []
    
    # Create sample times
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=60)
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=horizon_seconds + 1)
    
    current_time = start_time
    sample_count = 0
    
    while current_time < end_time and sample_count < max_samples:
        # Extract features
        features = extract_features(ticks_df, current_time, window_seconds=30)
        features_list.append(features)
        
        # Get label
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(current_time))
        future_time = current_time + timedelta(seconds=horizon_seconds)
        future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
        
        if current_idx < len(ticks_df) and future_idx < len(ticks_df):
            current_price = ticks_df.iloc[current_idx]['price']
            future_price = ticks_df.iloc[future_idx]['price']
            price_change = (future_price - current_price) / current_price
            
            # Adjust FLAT threshold based on horizon
            flat_threshold = 0.0001 * horizon_seconds  # Scale with horizon
            
            if abs(price_change) < flat_threshold:
                label = 0
            elif price_change > 0:
                label = 1
            else:
                label = -1
        else:
            label = 0
        
        labels.append(label)
        
        current_time += timedelta(seconds=sample_interval)
        sample_count += 1
        
        if sample_count % 2000 == 0:
            print(f"  Processed {sample_count} samples...")
    
    features_df = pd.DataFrame(features_list)
    labels_array = np.array(labels)
    
    print(f"Built dataset with {len(features_df)} samples")
    print(f"Label distribution: UP={np.sum(labels_array == 1)}, DOWN={np.sum(labels_array == -1)}, FLAT={np.sum(labels_array == 0)}")
    
    return features_df, labels_array


def train_model(features_df: pd.DataFrame, labels: np.ndarray, horizon_seconds: int):
    """Train and evaluate model."""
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
    print(f"FINAL RESULTS ({horizon_seconds}-SECOND PREDICTION)")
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
    print("LONGER HORIZON PREDICTION")
    print("=" * 80)
    
    # Load data
    ticks_df = load_data()
    
    if ticks_df.empty:
        print("No data loaded")
        return
        
    # Test different horizons
    horizons = [5, 10, 30, 60]  # 5s, 10s, 30s, 60s
    results = {}
    
    for horizon in horizons:
        print(f"\n{'='*80}")
        print(f"Testing {horizon}-second prediction...")
        print(f"{'='*80}")
        
        features_df, labels = build_dataset(ticks_df, horizon_seconds=horizon, sample_interval=10, max_samples=8000)
        
        if len(features_df) > 0:
            da = train_model(features_df, labels, horizon)
            results[horizon] = da
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    for horizon, da in results.items():
        print(f"{horizon}-second DA: {da:.2%}")


if __name__ == "__main__":
    main()
