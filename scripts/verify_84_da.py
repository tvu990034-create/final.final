#!/usr/bin/env python3
"""
Verify the 84.13% DA result and check for any issues.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


def verify_result():
    """Verify the 84.13% DA result."""
    print("=" * 80)
    print("VERIFYING 84.13% DA RESULT")
    print("=" * 80)
    
    # Load a smaller dataset for verification
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files = manifest[manifest['year'] == 2025].head(30)  # Smaller subset
    
    print(f"Loading {len(files)} files for verification...")
    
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
        ticks_df = pd.concat(all_data, ignore_index=True)
        ticks_df = ticks_df.sort_values('timestamp').reset_index(drop=True)
        print(f"Loaded {len(ticks_df):,} ticks")
    else:
        print("No data loaded")
        return
    
    # Create sample times
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=60)
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=2)
    
    sample_times = []
    current_time = start_time
    while current_time < end_time and len(sample_times) < 5000:
        sample_times.append(current_time)
        current_time += timedelta(seconds=10)
    
    print(f"Created {len(sample_times)} sample times")
    
    # Extract features and labels
    features_list = []
    labels = []
    
    for decision_time in sample_times:
        # Extract features (same as main script)
        window_start = decision_time - timedelta(seconds=10)
        window_ticks = ticks_df[
            (ticks_df['timestamp'] >= window_start) & 
            (ticks_df['timestamp'] <= decision_time)
        ]
        
        if len(window_ticks) < 3:
            features_list.append({
                'price_change': 0, 'price_volatility': 0, 'volume_imbalance': 0,
                'tick_count': 0, 'avg_volume': 0, 'momentum': 0, 'price_range': 0,
                'buy_ratio': 0.5, 'volume_std': 0, 'total_volume': 0,
                'hour': decision_time.hour, 'is_morning': 1 if decision_time.hour < 12 else 0,
                'is_afternoon': 1 if decision_time.hour >= 13 else 0
            })
        else:
            prices = window_ticks['price'].values
            volumes = window_ticks['volume'].values
            sides = window_ticks['side'].values
            
            features = {}
            features['price_change'] = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
            features['price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
            features['price_range'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
            features['avg_volume'] = np.mean(volumes)
            features['volume_std'] = np.std(volumes)
            features['total_volume'] = np.sum(volumes)
            
            buy_volume = np.sum(volumes[sides == 1])
            sell_volume = np.sum(volumes[sides == -1])
            total_volume = buy_volume + sell_volume
            features['volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
            features['buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
            
            features['tick_count'] = len(window_ticks)
            features['tick_frequency'] = len(window_ticks) / 10.0
            
            if len(prices) >= 5:
                features['momentum'] = (prices[-1] - prices[-5]) / prices[-5] if prices[-5] > 0 else 0
            else:
                features['momentum'] = 0
            
            features['hour'] = decision_time.hour
            features['is_morning'] = 1 if decision_time.hour < 12 else 0
            features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
            
            features_list.append(features)
        
        # Get label
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(decision_time))
        future_time = decision_time + timedelta(seconds=1)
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
    
    features_df = pd.DataFrame(features_list)
    labels = np.array(labels)
    
    # Remove FLAT samples
    features_df = features_df.fillna(0)
    directional_mask = labels != 0
    X = features_df[directional_mask]
    y = (labels[directional_mask] == 1).astype(int)
    
    print(f"\nDirectional samples: {len(X)}")
    print(f"UP: {np.sum(y == 1)}, DOWN: {np.sum(y == 0)}")
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train/test split
    n_samples = len(X)
    train_size = int(0.7 * n_samples)
    val_size = int(0.15 * n_samples)
    
    X_train = X_scaled[:train_size]
    y_train = y[:train_size]
    X_val = X_scaled[train_size:train_size+val_size]
    y_val = y[train_size:train_size+val_size]
    X_test = X_scaled[train_size+val_size:]
    y_test = y[train_size+val_size:]
    
    # Train model
    model = GradientBoostingClassifier(n_estimators=50, random_state=42, max_depth=3, min_samples_split=10)
    model.fit(X_train, y_train)
    
    # Validation
    val_proba = model.predict_proba(X_val)[:, 1]
    val_pred = model.predict(X_val)
    val_acc = accuracy_score(y_val, val_pred)
    
    # Test
    test_proba = model.predict_proba(X_test)[:, 1]
    test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, test_pred)
    
    print(f"\nValidation accuracy: {val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")
    print(f"Test samples: {len(X_test)}")
    print(f"Test correct: {np.sum(test_pred == y_test)}")
    
    # Check for any issues
    print(f"\nChecking for issues:")
    print(f"  Feature count: {X.shape[1]}")
    print(f"  Train samples: {len(X_train)}")
    print(f"  Val samples: {len(X_val)}")
    print(f"  Test samples: {len(X_test)}")
    
    # Check feature importance
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
        feature_names = X.columns.tolist()
        
        print(f"\nTop 5 features:")
        for i in range(min(5, len(feature_names))):
            idx = np.argmax(importances)
            print(f"  {feature_names[idx]}: {importances[idx]:.4f}")
            importances[idx] = 0  # Remove for next iteration
    
    print("\n" + "=" * 80)
    print("VERIFICATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    verify_result()
