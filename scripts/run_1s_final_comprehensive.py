#!/usr/bin/env python3
"""
Final comprehensive 1-second prediction approach.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')


def load_data():
    """Load comprehensive tick data."""
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    
    # Load 2025 and 2026 data
    for year in [2025, 2026]:
        files = manifest[manifest['year'] == year].head(100)  # More files
        print(f"Loading {len(files)} files from {year}...")
        
        for idx, row in files.iterrows():
            file_path = Path(f"external/data/data/{year}/{row['filename']}")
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
        print(f"Loaded {len(combined):,} total ticks")
        return combined
    else:
        return pd.DataFrame()


def extract_features(ticks_df: pd.DataFrame, decision_time: pd.Timestamp) -> Dict[str, float]:
    """Extract comprehensive features."""
    # Multiple time windows
    windows = {
        '5s': 5,
        '10s': 10,
        '30s': 30,
        '60s': 60
    }
    
    features = {}
    
    for window_name, window_seconds in windows.items():
        window_start = decision_time - timedelta(seconds=window_seconds)
        window_ticks = ticks_df[
            (ticks_df['timestamp'] >= window_start) & 
            (ticks_df['timestamp'] <= decision_time)
        ]
        
        if len(window_ticks) < 3:
            continue
        
        prices = window_ticks['price'].values
        volumes = window_ticks['volume'].values
        sides = window_ticks['side'].values
        
        # Price features
        features[f'{window_name}_price_change'] = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
        features[f'{window_name}_price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
        features[f'{window_name}_price_range'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
        
        # Volume features
        features[f'{window_name}_avg_volume'] = np.mean(volumes)
        features[f'{window_name}_volume_std'] = np.std(volumes)
        features[f'{window_name}_total_volume'] = np.sum(volumes)
        
        # Order flow features
        buy_volume = np.sum(volumes[sides == 1])
        sell_volume = np.sum(volumes[sides == -1])
        total_volume = buy_volume + sell_volume
        features[f'{window_name}_volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
        features[f'{window_name}_buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
        
        # Tick features
        features[f'{window_name}_tick_count'] = len(window_ticks)
        features[f'{window_name}_tick_frequency'] = len(window_ticks) / window_seconds
        
        # Momentum
        if len(prices) >= 5:
            features[f'{window_name}_momentum'] = (prices[-1] - prices[-5]) / prices[-5] if prices[-5] > 0 else 0
        else:
            features[f'{window_name}_momentum'] = 0
    
    # Cross-window features
    if '5s_price_change' in features and '30s_price_change' in features:
        features['momentum_acceleration'] = features['5s_price_change'] - features['30s_price_change']
    
    if '10s_volume_imbalance' in features and '60s_volume_imbalance' in features:
        features['order_flow_acceleration'] = features['10s_volume_imbalance'] - features['60s_volume_imbalance']
    
    # Time features
    features['hour'] = decision_time.hour
    features['minute'] = decision_time.minute
    features['is_morning'] = 1 if decision_time.hour < 12 else 0
    features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
    
    return features


def build_dataset(ticks_df: pd.DataFrame, horizon_seconds: int = 1, sample_interval: int = 5, max_samples: int = 20000) -> Tuple[pd.DataFrame, np.ndarray]:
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
        features = extract_features(ticks_df, current_time)
        features_list.append(features)
        
        # Get label
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(current_time))
        future_time = current_time + timedelta(seconds=horizon_seconds)
        future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
        
        if current_idx < len(ticks_df) and future_idx < len(ticks_df):
            current_price = ticks_df.iloc[current_idx]['price']
            future_price = ticks_df.iloc[future_idx]['price']
            price_change = (future_price - current_price) / current_price
            
            if abs(price_change) < 0.0001:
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


def train_final_model(features_df: pd.DataFrame, labels: np.ndarray):
    """Train final comprehensive model."""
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
        'gb': GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=3, min_samples_split=10),
        'et': ExtraTreesClassifier(n_estimators=100, random_state=42, max_depth=5),
        'hgb': HistGradientBoostingClassifier(max_iter=50, random_state=42),
        'lr': LogisticRegression(random_state=42, max_iter=1000, C=0.1)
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
    
    # Select best models for ensemble
    best_models = sorted(cv_results.keys(), key=lambda k: np.mean(cv_results[k]), reverse=True)[:3]
    print(f"\nBest models for ensemble: {best_models}")
    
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
    
    # Train ensemble
    ensemble_models = {}
    val_probas = []
    test_probas = []
    
    for name in best_models:
        model = models[name]
        model.fit(X_train, y_train)
        ensemble_models[name] = model
        
        val_proba = model.predict_proba(X_val)[:, 1]
        test_proba = model.predict_proba(X_test)[:, 1]
        val_probas.append(val_proba)
        test_probas.append(test_proba)
    
    # Ensemble predictions
    val_ensemble_proba = np.mean(val_probas, axis=0)
    test_ensemble_proba = np.mean(test_probas, axis=0)
    
    # Optimize threshold on validation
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
    print("FINAL RESULTS")
    print(f"{'='*80}")
    print(f"Test DA: {test_da:.2%}")
    print(f"Coverage: 100.00%")
    print(f"Correct: {correct}")
    print(f"Total: {total}")
    print(f"Threshold: {best_threshold:.3f}")
    print(f"Ensemble models: {best_models}")
    
    # Save results
    results_dir = Path("test_data/reports")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'test_da': test_da,
        'test_coverage': 1.0,
        'correct': int(correct),
        'total': int(total),
        'threshold': best_threshold,
        'validation_da': best_da,
        'ensemble_models': best_models,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(results_dir / "FINAL_1S_PREDICTION_RESULTS.json", 'w') as f:
        import json
        json.dump(results, f, indent=2)
        
    print(f"\nResults saved to {results_dir}")
    
    return test_da


def main():
    """Main function."""
    print("=" * 80)
    print("FINAL COMPREHENSIVE 1-SECOND PREDICTION")
    print("=" * 80)
    
    # Load comprehensive data
    ticks_df = load_data()
    
    if ticks_df.empty:
        print("No data loaded")
        return
        
    # Build dataset
    features_df, labels = build_dataset(ticks_df, horizon_seconds=1, sample_interval=5, max_samples=20000)
    
    # Train final model
    train_final_model(features_df, labels)


if __name__ == "__main__":
    main()
