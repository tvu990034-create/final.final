#!/usr/bin/env python3
"""
Multi-horizon 1-second directional prediction with advanced features.
"""

import sys
import os
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available")


class AdvancedFeatureExtractor:
    """Advanced feature extraction for short-term prediction."""
    
    def __init__(self):
        self.feature_names = []
        
    def extract_features(self, ticks_df: pd.DataFrame, decision_time: pd.Timestamp, horizon_seconds: int = 1) -> Dict[str, float]:
        """Extract advanced features for prediction."""
        # Get ticks in multiple windows
        windows = {
            '1s': 1,
            '5s': 5,
            '10s': 10,
            '30s': 30,
            '60s': 60
        }
        
        features = {}
        
        # Extract features for each window
        for window_name, window_seconds in windows.items():
            window_start = decision_time - timedelta(seconds=window_seconds)
            window_ticks = ticks_df[
                (ticks_df['timestamp'] >= window_start) & 
                (ticks_df['timestamp'] <= decision_time)
            ]
            
            if len(window_ticks) < 2:
                continue
            
            prices = window_ticks['price'].values
            volumes = window_ticks['volume'].values
            sides = window_ticks['side'].values
            
            # Price features
            features[f'{window_name}_price_change'] = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
            features[f'{window_name}_price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
            features[f'{window_name}_price_range'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
            
            # Volume features
            features[f'{window_name}_total_volume'] = np.sum(volumes)
            features[f'{window_name}_avg_volume'] = np.mean(volumes)
            features[f'{window_name}_volume_std'] = np.std(volumes)
            
            # Order flow features
            buy_volume = np.sum(volumes[sides == 1])
            sell_volume = np.sum(volumes[sides == -1])
            total_volume = buy_volume + sell_volume
            
            features[f'{window_name}_volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
            features[f'{window_name}_buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
            features[f'{window_name}_sell_ratio'] = sell_volume / total_volume if total_volume > 0 else 0.5
            
            # Tick features
            features[f'{window_name}_tick_count'] = len(window_ticks)
            features[f'{window_name}_tick_frequency'] = len(window_ticks) / window_seconds
            
            # Momentum
            if len(prices) >= 5:
                features[f'{window_name}_momentum_5'] = (prices[-1] - prices[-5]) / prices[-5] if prices[-5] > 0 else 0
            else:
                features[f'{window_name}_momentum_5'] = 0
                
            if len(prices) >= 10:
                features[f'{window_name}_momentum_10'] = (prices[-1] - prices[-10]) / prices[-10] if prices[-10] > 0 else 0
            else:
                features[f'{window_name}_momentum_10'] = 0
        
        # Cross-window features
        if '5s_price_change' in features and '30s_price_change' in features:
            features['momentum_acceleration'] = features['5s_price_change'] - features['30s_price_change']
        
        if '1s_volume_imbalance' in features and '10s_volume_imbalance' in features:
            features['order_flow_acceleration'] = features['1s_volume_imbalance'] - features['10s_volume_imbalance']
        
        # Time features
        features['hour'] = decision_time.hour
        features['minute'] = decision_time.minute
        features['second'] = decision_time.second
        features['is_morning'] = 1 if decision_time.hour < 12 else 0
        features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
        features['is_open'] = 1 if 9 <= decision_time.hour < 15 else 0
        
        # Day of week
        features['day_of_week'] = decision_time.weekday()
        
        return features


def build_dataset(ticks_df: pd.DataFrame, horizon_seconds: int = 1, sample_interval: int = 5, max_samples: int = 10000) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build dataset for prediction."""
    print(f"Building dataset for {horizon_seconds}-second prediction...")
    
    extractor = AdvancedFeatureExtractor()
    features_list = []
    labels = []
    
    # Create sample times
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=60)  # Warmup
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=horizon_seconds + 1)
    
    current_time = start_time
    sample_count = 0
    
    while current_time < end_time and sample_count < max_samples:
        # Extract features
        features = extractor.extract_features(ticks_df, current_time, horizon_seconds)
        features_list.append(features)
        
        # Get label
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(current_time))
        future_time = current_time + timedelta(seconds=horizon_seconds)
        future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
        
        if current_idx < len(ticks_df) and future_idx < len(ticks_df):
            current_price = ticks_df.iloc[current_idx]['price']
            future_price = ticks_df.iloc[future_idx]['price']
            price_change = (future_price - current_price) / current_price
            
            if abs(price_change) < 0.00005:
                label = 0  # FLAT
            elif price_change > 0:
                label = 1  # UP
            else:
                label = -1  # DOWN
        else:
            label = 0  # FLAT if insufficient data
        
        labels.append(label)
        
        current_time += timedelta(seconds=sample_interval)
        sample_count += 1
        
        if sample_count % 1000 == 0:
            print(f"  Processed {sample_count} samples...")
    
    features_df = pd.DataFrame(features_list)
    labels_array = np.array(labels)
    
    print(f"Built dataset with {len(features_df)} samples")
    print(f"Label distribution: UP={np.sum(labels_array == 1)}, DOWN={np.sum(labels_array == -1)}, FLAT={np.sum(labels_array == 0)}")
    
    return features_df, labels_array


def train_and_evaluate(features_df: pd.DataFrame, labels: np.ndarray, horizon_seconds: int):
    """Train and evaluate model."""
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available")
        return
        
    # Remove rows with NaN values
    features_df = features_df.fillna(0)
    
    # Remove FLAT samples
    directional_mask = labels != 0
    X = features_df[directional_mask]
    y = (labels[directional_mask] == 1).astype(int)
    
    print(f"\nDirectional samples: {len(X)}")
    print(f"UP: {np.sum(y == 1)}, DOWN: {np.sum(y == 0)}")
    
    if len(X) < 100:
        print("Insufficient data for training")
        return
        
    # Chronological split
    n_samples = len(X)
    train_size = int(0.6 * n_samples)
    val_size = int(0.2 * n_samples)
    
    X_train = X.iloc[:train_size]
    y_train = y[:train_size]
    X_val = X.iloc[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X.iloc[train_size+val_size:]
    y_test = y[train_size+val_size:]
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {
        'rf': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'gb': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5),
        'et': ExtraTreesClassifier(n_estimators=100, random_state=42, max_depth=10),
        'hgb': HistGradientBoostingClassifier(max_iter=100, random_state=42)
    }
    
    print("Training models...")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        val_pred = model.predict(X_val_scaled)
        val_acc = accuracy_score(y_val, val_pred)
        print(f"  {name}: Val accuracy = {val_acc:.4f}")
    
    # Ensemble predictions
    val_probas = []
    test_probas = []
    
    for name, model in models.items():
        val_proba = model.predict_proba(X_val_scaled)[:, 1]
        test_proba = model.predict_proba(X_test_scaled)[:, 1]
        val_probas.append(val_proba)
        test_probas.append(test_proba)
    
    val_ensemble_proba = np.mean(val_probas, axis=0)
    test_ensemble_proba = np.mean(test_probas, axis=0)
    
    # Optimize threshold
    best_threshold = 0.5
    best_da = 0
    
    for threshold in np.arange(0.3, 0.8, 0.05):
        val_pred = (val_ensemble_proba >= threshold).astype(int)
        correct = np.sum(val_pred == y_val)
        total = len(y_val)
        da = correct / total if total > 0 else 0
        
        if da > best_da:
            best_da = da
            best_threshold = threshold
    
    print(f"Best threshold: {best_threshold:.3f}")
    print(f"Validation DA: {best_da:.2%}")
    
    # Test predictions
    test_pred = (test_ensemble_proba >= best_threshold).astype(int)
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
    
    return test_da


def main():
    """Main function."""
    print("=" * 80)
    print("MULTI-HORIZON DIRECTIONAL PREDICTION")
    print("=" * 80)
    
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available")
        return
        
    # Load data
    print("Loading tick data...")
    all_data = []
    
    # Load 2025 data
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files_2025 = manifest[manifest['year'] == 2025].head(30)
    
    for idx, row in files_2025.iterrows():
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
            print(f"Error loading {file_path}: {e}")
            continue
    
    if not all_data:
        print("No data loaded")
        return
        
    ticks_df = pd.concat(all_data, ignore_index=True)
    ticks_df = ticks_df.sort_values('timestamp').reset_index(drop=True)
    print(f"Loaded {len(ticks_df):,} ticks")
    
    # Test different horizons
    horizons = [1, 5, 10, 30]
    results = {}
    
    for horizon in horizons:
        print(f"\n{'='*80}")
        print(f"Testing {horizon}-second prediction...")
        print(f"{'='*80}")
        
        features_df, labels = build_dataset(ticks_df, horizon_seconds=horizon, sample_interval=5, max_samples=5000)
        
        if len(features_df) > 0:
            da = train_and_evaluate(features_df, labels, horizon)
            results[horizon] = da
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    for horizon, da in results.items():
        print(f"{horizon}-second DA: {da:.2%}")


if __name__ == "__main__":
    main()
