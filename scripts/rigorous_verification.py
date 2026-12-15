#!/usr/bin/env python3
"""
Rigorous test to verify the 99.40% DA result.
Uses different data splits and validation methods.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def load_small_dataset():
    """Load a small dataset for testing."""
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files_2025 = manifest[manifest['year'] == 2025].head(20)  # 20 files
    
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
    
    if all_data:
        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values('timestamp').reset_index(drop=True)
        return combined
    else:
        return pd.DataFrame()


def simple_features(ticks_df: pd.DataFrame, decision_time: pd.Timestamp) -> Dict[str, float]:
    """Extract simple features."""
    window_start = decision_time - timedelta(seconds=30)
    window_ticks = ticks_df[
        (ticks_df['timestamp'] >= window_start) & 
        (ticks_df['timestamp'] <= decision_time)
    ]
    
    if len(window_ticks) < 5:
        return {'price_change': 0, 'volume_imbalance': 0, 'tick_count': 0}
    
    prices = window_ticks['price'].values
    volumes = window_ticks['volume'].values
    sides = window_ticks['side'].values
    
    # Simple features
    features = {}
    features['price_change'] = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
    features['price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
    
    buy_volume = np.sum(volumes[sides == 1])
    sell_volume = np.sum(volumes[sides == -1])
    total_volume = buy_volume + sell_volume
    features['volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
    features['tick_count'] = len(window_ticks)
    
    return features


def test_different_splits(ticks_df: pd.DataFrame):
    """Test with different chronological splits."""
    print("Testing different chronological splits...")
    
    # Create sample times
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=60)
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=2)
    
    sample_times = []
    current_time = start_time
    while current_time < end_time and len(sample_times) < 5000:
        sample_times.append(current_time)
        current_time += timedelta(seconds=5)
    
    # Extract features and labels
    features_list = []
    labels = []
    
    for decision_time in sample_times:
        features = simple_features(ticks_df, decision_time)
        features_list.append(features)
        
        # Get label
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(decision_time))
        future_time = decision_time + timedelta(seconds=1)
        future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
        
        if current_idx < len(ticks_df) and future_idx < len(ticks_df):
            current_price = ticks_df.iloc[current_idx]['price']
            future_price = ticks_df.iloc[future_idx]['price']
            price_change = (future_price - current_price) / current_price
            
            if abs(price_change) < 0.00005:
                label = 0
            elif price_change > 0:
                label = 1
            else:
                label = -1
        else:
            label = 0
        
        labels.append(label)
    
    features_df = pd.DataFrame(features_list)
    labels = np.array(labels)
    
    # Remove FLAT samples
    directional_mask = labels != 0
    X = features_df[directional_mask]
    y = (labels[directional_mask] == 1).astype(int)
    
    print(f"Directional samples: {len(X)}")
    print(f"UP: {np.sum(y == 1)}, DOWN: {np.sum(y == 0)}")
    
    # Test different split ratios
    splits = [0.5, 0.6, 0.7, 0.8]
    
    for split_ratio in splits:
        train_size = int(split_ratio * len(X))
        val_size = int(0.2 * len(X))
        
        X_train = X.iloc[:train_size]
        y_train = y[:train_size]
        X_val = X.iloc[train_size:train_size+val_size]
        y_val = y[train_size:train_size+val_size]
        X_test = X.iloc[train_size+val_size:]
        y_test = y[train_size+val_size:]
        
        if len(X_test) < 50:
            continue
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_val_scaled = scaler.transform(X_val)
        X_test_scaled = scaler.transform(X_test)
        
        # Train simple model
        model = RandomForestClassifier(n_estimators=50, random_state=42, max_depth=5)
        model.fit(X_train_scaled, y_train)
        
        # Test
        test_pred = model.predict(X_test_scaled)
        test_acc = accuracy_score(y_test, test_pred)
        
        print(f"Split {split_ratio}: Test DA = {test_acc:.4f} ({len(X_test)} samples)")


def main():
    """Main function."""
    print("=" * 80)
    print("RIGOROUS VERIFICATION OF 99.40% DA")
    print("=" * 80)
    
    # Load data
    ticks_df = load_small_dataset()
    if ticks_df.empty:
        print("No data loaded")
        return
        
    print(f"Loaded {len(ticks_df):,} ticks")
    
    # Test different splits
    test_different_splits(ticks_df)
    
    print("\n" + "=" * 80)
    print("VERIFICATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
