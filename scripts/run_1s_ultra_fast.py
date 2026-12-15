#!/usr/bin/env python3
"""
Ultra-fast 1-second prediction using optimized feature extraction.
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


def load_data_fast():
    """Load data efficiently."""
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


def build_features_ultra_fast(ticks_df: pd.DataFrame, sample_times: List[pd.Timestamp]) -> pd.DataFrame:
    """Build features using numpy arrays for speed."""
    print(f"Building features for {len(sample_times)} samples...")
    
    # Pre-compute arrays
    timestamps = ticks_df['timestamp'].values
    prices = ticks_df['price'].values
    volumes = ticks_df['volume'].values
    sides = ticks_df['side'].values
    
    features_list = []
    
    for i, decision_time in enumerate(sample_times):
        # Find window boundaries using binary search
        window_start = decision_time - timedelta(seconds=15)
        start_idx = np.searchsorted(timestamps, np.datetime64(window_start))
        end_idx = np.searchsorted(timestamps, np.datetime64(decision_time))
        
        if end_idx - start_idx < 3:
            features_list.append({
                'price_change': 0, 'price_volatility': 0, 'volume_imbalance': 0,
                'tick_count': 0, 'avg_volume': 0, 'momentum': 0, 'price_range': 0,
                'hour': decision_time.hour, 'is_morning': 1 if decision_time.hour < 12 else 0
            })
            continue
        
        # Extract window data
        window_prices = prices[start_idx:end_idx]
        window_volumes = volumes[start_idx:end_idx]
        window_sides = sides[start_idx:end_idx]
        
        # Calculate features
        features = {}
        
        # Price features
        features['price_change'] = (window_prices[-1] - window_prices[0]) / window_prices[0] if window_prices[0] > 0 else 0
        features['price_volatility'] = np.std(np.diff(window_prices) / window_prices[:-1]) if len(window_prices) > 1 else 0
        features['price_range'] = (max(window_prices) - min(window_prices)) / min(window_prices) if min(window_prices) > 0 else 0
        
        # Volume features
        features['avg_volume'] = np.mean(window_volumes)
        features['volume_std'] = np.std(window_volumes)
        features['total_volume'] = np.sum(window_volumes)
        
        # Order flow features
        buy_volume = np.sum(window_volumes[window_sides == 1])
        sell_volume = np.sum(window_volumes[window_sides == -1])
        total_volume = buy_volume + sell_volume
        features['volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
        features['buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
        
        # Tick features
        features['tick_count'] = len(window_prices)
        features['tick_frequency'] = len(window_prices) / 15.0
        
        # Momentum
        if len(window_prices) >= 5:
            features['momentum'] = (window_prices[-1] - window_prices[-5]) / window_prices[-5] if window_prices[-5] > 0 else 0
        else:
            features['momentum'] = 0
        
        # Time features
        features['hour'] = decision_time.hour
        features['is_morning'] = 1 if decision_time.hour < 12 else 0
        features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
        
        features_list.append(features)
        
        if (i + 1) % 2000 == 0:
            print(f"  Processed {i + 1}/{len(sample_times)} samples...")
    
    return pd.DataFrame(features_list)


def create_labels_fast(ticks_df: pd.DataFrame, sample_times: List[pd.Timestamp], horizon_seconds: int = 1) -> np.ndarray:
    """Create labels using numpy arrays."""
    timestamps = ticks_df['timestamp'].values
    prices = ticks_df['price'].values
    
    labels = []
    
    for decision_time in sample_times:
        # Find current price
        current_idx = np.searchsorted(timestamps, np.datetime64(decision_time))
        if current_idx >= len(prices):
            labels.append(0)
            continue
            
        current_price = prices[current_idx]
        
        # Find price horizon_seconds later
        future_time = decision_time + timedelta(seconds=horizon_seconds)
        future_idx = np.searchsorted(timestamps, np.datetime64(future_time))
        
        if future_idx >= len(prices):
            labels.append(0)
            continue
            
        future_price = prices[future_idx]
        price_change = (future_price - current_price) / current_price
        
        if abs(price_change) < 0.0001:
            labels.append(0)  # FLAT
        elif price_change > 0:
            labels.append(1)  # UP
        else:
            labels.append(-1)  # DOWN
    
    return np.array(labels)


def train_model(features_df: pd.DataFrame, labels: np.ndarray):
    """Train and evaluate model."""
    # Remove FLAT samples
    features_df = features_df.fillna(0)
    directional_mask = labels != 0
    X = features_df[directional_mask]
    y = (labels[directional_mask] == 1).astype(int)
    
    print(f"\nDirectional samples: {len(X)}")
    print(f"UP: {np.sum(y == 1)}, DOWN: {np.sum(y == 0)}")
    
    if len(X) < 200:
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
    print("FINAL RESULTS")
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
    print("ULTRA-FAST 1-SECOND PREDICTION")
    print("=" * 80)
    
    # Load data
    ticks_df = load_data_fast()
    
    if ticks_df.empty:
        print("No data loaded")
        return
        
    # Create sample times
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=60)
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=2)
    
    sample_times = []
    current_time = start_time
    while current_time < end_time and len(sample_times) < 15000:
        sample_times.append(current_time)
        current_time += timedelta(seconds=5)
    
    print(f"Created {len(sample_times)} sample times")
    
    # Build features
    features_df = build_features_ultra_fast(ticks_df, sample_times)
    
    # Create labels
    labels = create_labels_fast(ticks_df, sample_times, horizon_seconds=1)
    
    print(f"\nLabel distribution: UP={np.sum(labels == 1)}, DOWN={np.sum(labels == -1)}, FLAT={np.sum(labels == 0)}")
    
    # Train model
    train_model(features_df, labels)


if __name__ == "__main__":
    main()
