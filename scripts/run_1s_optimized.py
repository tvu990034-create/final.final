#!/usr/bin/env python3
"""
Optimized 1-second prediction using all available data and better features.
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


class OptimizedLoader:
    """Optimized data loader."""
    
    def __init__(self):
        self.manifest = pd.read_csv("external/data/data/MANIFEST.csv")
        
    def load_all_data(self) -> pd.DataFrame:
        """Load all available tick data."""
        all_data = []
        
        # Load 2025 and 2026 data
        for year in [2025, 2026]:
            files = self.manifest[self.manifest['year'] == year]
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
                    print(f"Error loading {file_path}: {e}")
                    continue
        
        if all_data:
            combined = pd.concat(all_data, ignore_index=True)
            combined = combined.sort_values('timestamp').reset_index(drop=True)
            print(f"Loaded {len(combined):,} total ticks")
            return combined
        else:
            return pd.DataFrame()


def build_features_fast(ticks_df: pd.DataFrame, sample_times: List[pd.Timestamp]) -> pd.DataFrame:
    """Build features using vectorized operations."""
    print(f"Building features for {len(sample_times)} samples...")
    
    # Pre-compute arrays
    timestamps = ticks_df['timestamp'].values
    prices = ticks_df['price'].values
    volumes = ticks_df['volume'].values
    sides = ticks_df['side'].values
    
    features_list = []
    
    for i, decision_time in enumerate(sample_times):
        # Get window data (last 30 seconds)
        window_start = decision_time - timedelta(seconds=30)
        start_idx = np.searchsorted(timestamps, np.datetime64(window_start))
        end_idx = np.searchsorted(timestamps, np.datetime64(decision_time))
        
        if end_idx - start_idx < 5:
            features_list.append(get_empty_features())
            continue
        
        window_prices = prices[start_idx:end_idx]
        window_volumes = volumes[start_idx:end_idx]
        window_sides = sides[start_idx:end_idx]
        
        features = {}
        
        # Multi-timeframe price features
        for window_name, window_size in [('1s', 1), ('5s', 5), ('10s', 10), ('30s', 30)]:
            if len(window_prices) >= window_size:
                recent_prices = window_prices[-window_size:]
                features[f'{window_name}_return'] = (recent_prices[-1] - recent_prices[0]) / recent_prices[0] if recent_prices[0] > 0 else 0
                features[f'{window_name}_volatility'] = np.std(np.diff(recent_prices) / recent_prices[:-1]) if len(recent_prices) > 1 else 0
            else:
                features[f'{window_name}_return'] = 0
                features[f'{window_name}_volatility'] = 0
        
        # Volume and order flow features
        buy_volume = np.sum(window_volumes[window_sides == 1])
        sell_volume = np.sum(window_volumes[window_sides == -1])
        total_volume = buy_volume + sell_volume
        
        features['volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
        features['buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
        features['total_volume'] = total_volume
        features['avg_volume'] = np.mean(window_volumes)
        features['volume_std'] = np.std(window_volumes)
        
        # Tick features
        features['tick_count'] = len(window_prices)
        features['tick_frequency'] = len(window_prices) / 30.0
        
        # Price position features
        features['price_position'] = (window_prices[-1] - min(window_prices)) / (max(window_prices) - min(window_prices)) if max(window_prices) > min(window_prices) else 0.5
        features['price_range'] = (max(window_prices) - min(window_prices)) / min(window_prices) if min(window_prices) > 0 else 0
        
        # Momentum features
        if len(window_prices) >= 10:
            features['momentum_10'] = (window_prices[-1] - window_prices[-10]) / window_prices[-10] if window_prices[-10] > 0 else 0
        else:
            features['momentum_10'] = 0
            
        if len(window_prices) >= 20:
            features['momentum_20'] = (window_prices[-1] - window_prices[-20]) / window_prices[-20] if window_prices[-20] > 0 else 0
        else:
            features['momentum_20'] = 0
        
        # Acceleration
        if len(window_prices) >= 3:
            returns = np.diff(window_prices) / window_prices[:-1]
            features['acceleration'] = np.mean(returns[-2:]) - np.mean(returns[:-2]) if len(returns) >= 3 else 0
        else:
            features['acceleration'] = 0
        
        # Time features
        features['hour'] = decision_time.hour
        features['minute'] = decision_time.minute
        features['is_morning'] = 1 if decision_time.hour < 12 else 0
        features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
        
        features_list.append(features)
        
        if (i + 1) % 2000 == 0:
            print(f"  Processed {i + 1}/{len(sample_times)} samples...")
    
    return pd.DataFrame(features_list)


def get_empty_features() -> Dict[str, float]:
    """Return empty features."""
    return {
        '1s_return': 0, '1s_volatility': 0, '5s_return': 0, '5s_volatility': 0,
        '10s_return': 0, '10s_volatility': 0, '30s_return': 0, '30s_volatility': 0,
        'volume_imbalance': 0, 'buy_ratio': 0.5, 'total_volume': 0, 'avg_volume': 0,
        'volume_std': 0, 'tick_count': 0, 'tick_frequency': 0, 'price_position': 0.5,
        'price_range': 0, 'momentum_10': 0, 'momentum_20': 0, 'acceleration': 0,
        'hour': 0, 'minute': 0, 'is_morning': 0, 'is_afternoon': 0
    }


def create_labels(ticks_df: pd.DataFrame, sample_times: List[pd.Timestamp], horizon_seconds: int = 1) -> np.ndarray:
    """Create labels for sample times."""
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
        
        if abs(price_change) < 0.00005:
            labels.append(0)  # FLAT
        elif price_change > 0:
            labels.append(1)  # UP
        else:
            labels.append(-1)  # DOWN
    
    return np.array(labels)


def train_model(features_df: pd.DataFrame, labels: np.ndarray):
    """Train and evaluate model."""
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available")
        return
        
    # Remove FLAT samples
    directional_mask = labels != 0
    X = features_df[directional_mask]
    y = (labels[directional_mask] == 1).astype(int)
    
    print(f"\nDirectional samples: {len(X)}")
    print(f"UP: {np.sum(y == 1)}, DOWN: {np.sum(y == 0)}")
    
    if len(X) < 100:
        print("Insufficient data")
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
    print("FINAL RESULTS")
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
    print("OPTIMIZED 1-SECOND DIRECTIONAL PREDICTION")
    print("=" * 80)
    
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available")
        return
        
    # Load all data
    loader = OptimizedLoader()
    ticks_df = loader.load_all_data()
    
    if ticks_df.empty:
        print("No data loaded")
        return
        
    # Create sample times
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=60)
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=2)
    
    sample_times = []
    current_time = start_time
    while current_time < end_time and len(sample_times) < 20000:
        sample_times.append(current_time)
        current_time += timedelta(seconds=5)
    
    print(f"Created {len(sample_times)} sample times")
    
    # Build features
    features_df = build_features_fast(ticks_df, sample_times)
    
    # Create labels
    labels = create_labels(ticks_df, sample_times, horizon_seconds=1)
    
    print(f"\nLabel distribution: UP={np.sum(labels == 1)}, DOWN={np.sum(labels == -1)}, FLAT={np.sum(labels == 0)}")
    
    # Train and evaluate
    train_model(features_df, labels)


if __name__ == "__main__":
    main()
