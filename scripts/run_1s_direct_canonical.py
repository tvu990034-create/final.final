#!/usr/bin/env python3
"""
Efficient 1-second directional prediction using canonical tick data.
Uses order flow (MarketOrderType) and microstructure features.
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


class CanonicalDataLoader:
    """Load canonical tick data from manifest."""
    
    def __init__(self, data_dir: str = "external/data"):
        self.data_dir = Path(data_dir)
        self.manifest_path = self.data_dir / "data" / "MANIFEST.csv"
        self.manifest = None
        
    def load_manifest(self) -> pd.DataFrame:
        """Load manifest."""
        self.manifest = pd.read_csv(self.manifest_path)
        print(f"Loaded manifest with {len(self.manifest)} files")
        return self.manifest
        
    def load_tick_file(self, file_path: Path) -> pd.DataFrame:
        """Load a single tick file."""
        try:
            df = pd.read_csv(file_path, compression='gzip')
            df['timestamp'] = pd.to_datetime(df['DateTime'])
            df['price'] = pd.to_numeric(df['Price'], errors='coerce')
            df['volume'] = pd.to_numeric(df['Volume'], errors='coerce')
            df['side'] = df['MarketOrderType'].map({'B': 1, 'S': -1}).fillna(0)
            
            df = df.dropna(subset=['timestamp', 'price'])
            df = df[df['price'] > 0]
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            return df[['timestamp', 'price', 'volume', 'side']]
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return pd.DataFrame()
            
    def load_all_ticks(self, max_files: Optional[int] = None, year_filter: Optional[int] = None) -> pd.DataFrame:
        """Load tick files from manifest."""
        if self.manifest is None:
            self.load_manifest()
            
        all_ticks = []
        files_to_load = self.manifest
        
        if year_filter:
            files_to_load = files_to_load[files_to_load['year'] == year_filter]
        
        if max_files:
            files_to_load = files_to_load.head(max_files)
        
        print(f"Loading {len(files_to_load)} tick files...")
        
        for idx, row in files_to_load.iterrows():
            if idx % 20 == 0:
                print(f"  Loaded {idx}/{len(files_to_load)} files...")
                
            file_path = Path("external/data/data") / str(row['year']) / row['filename']
            if not file_path.exists():
                continue
                
            ticks = self.load_tick_file(file_path)
            if not ticks.empty:
                all_ticks.append(ticks)
                
        if all_ticks:
            combined = pd.concat(all_ticks, ignore_index=True)
            combined = combined.sort_values('timestamp').reset_index(drop=True)
            print(f"Loaded {len(combined):,} total ticks")
            return combined
        else:
            return pd.DataFrame()


class MicrostructureFeatures:
    """Extract microstructure features from tick data."""
    
    def __init__(self, window_seconds: int = 10):
        self.window_seconds = window_seconds
        
    def extract_features(self, ticks_df: pd.DataFrame, decision_time: pd.Timestamp) -> Dict[str, float]:
        """Extract features available at decision_time."""
        # Get ticks in the lookback window
        window_start = decision_time - timedelta(seconds=self.window_seconds)
        window_ticks = ticks_df[
            (ticks_df['timestamp'] >= window_start) & 
            (ticks_df['timestamp'] <= decision_time)
        ]
        
        if len(window_ticks) < 2:
            return self._empty_features()
            
        prices = window_ticks['price'].values
        volumes = window_ticks['volume'].values
        sides = window_ticks['side'].values
        timestamps = window_ticks['timestamp'].values
        
        features = {}
        
        # Price features
        current_price = prices[-1]
        features['price'] = current_price
        features['price_change'] = (prices[-1] - prices[0]) / prices[0] if prices[0] > 0 else 0
        features['price_volatility'] = np.std(np.diff(prices) / prices[:-1]) if len(prices) > 1 else 0
        features['price_range'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
        
        # Volume features
        features['total_volume'] = np.sum(volumes)
        features['avg_volume'] = np.mean(volumes)
        features['volume_std'] = np.std(volumes)
        features['volume_trend'] = np.polyfit(range(len(volumes)), volumes, 1)[0] if len(volumes) >= 2 else 0
        
        # Order flow features (key for short-term prediction)
        buy_volume = np.sum(volumes[sides == 1])
        sell_volume = np.sum(volumes[sides == -1])
        total_volume = buy_volume + sell_volume
        
        features['buy_volume'] = buy_volume
        features['sell_volume'] = sell_volume
        features['volume_imbalance'] = (buy_volume - sell_volume) / total_volume if total_volume > 0 else 0
        features['buy_ratio'] = buy_volume / total_volume if total_volume > 0 else 0.5
        features['sell_ratio'] = sell_volume / total_volume if total_volume > 0 else 0.5
        
        # Tick count features
        features['tick_count'] = len(window_ticks)
        features['tick_frequency'] = len(window_ticks) / self.window_seconds
        
        # Time-based features
        features['seconds_since_open'] = (decision_time - decision_time.replace(hour=9, minute=0, second=0)).total_seconds()
        features['is_morning'] = 1 if decision_time.hour < 12 else 0
        features['is_afternoon'] = 1 if decision_time.hour >= 13 else 0
        
        # Recent momentum
        if len(prices) >= 5:
            features['momentum_5'] = (prices[-1] - prices[-5]) / prices[-5] if prices[-5] > 0 else 0
        else:
            features['momentum_5'] = 0
            
        if len(prices) >= 10:
            features['momentum_10'] = (prices[-1] - prices[-10]) / prices[-10] if prices[-10] > 0 else 0
        else:
            features['momentum_10'] = 0
        
        # Price acceleration
        if len(prices) >= 3:
            returns = np.diff(prices) / prices[:-1]
            features['acceleration'] = np.mean(returns[-2:]) - np.mean(returns[:-2]) if len(returns) >= 3 else 0
        else:
            features['acceleration'] = 0
        
        return features
        
    def _empty_features(self) -> Dict[str, float]:
        """Return empty features."""
        return {
            'price': 0, 'price_change': 0, 'price_volatility': 0, 'price_range': 0,
            'total_volume': 0, 'avg_volume': 0, 'volume_std': 0, 'volume_trend': 0,
            'buy_volume': 0, 'sell_volume': 0, 'volume_imbalance': 0,
            'buy_ratio': 0.5, 'sell_ratio': 0.5, 'tick_count': 0, 'tick_frequency': 0,
            'seconds_since_open': 0, 'is_morning': 0, 'is_afternoon': 0,
            'momentum_5': 0, 'momentum_10': 0, 'acceleration': 0
        }


def build_prediction_dataset(ticks_df: pd.DataFrame, sample_interval_seconds: int = 10) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build dataset for 1-second prediction."""
    print("Building prediction dataset...")
    
    feature_extractor = MicrostructureFeatures(window_seconds=10)
    features_list = []
    labels = []
    timestamps = []
    
    # Sample at regular intervals
    start_time = ticks_df['timestamp'].min() + timedelta(seconds=30)  # Warmup
    end_time = ticks_df['timestamp'].max() - timedelta(seconds=2)  # Ensure future data exists
    
    current_time = start_time
    sample_count = 0
    
    # Pre-compute tick indices for efficiency
    timestamps_array = ticks_df['timestamp'].values
    prices_array = ticks_df['price'].values
    
    while current_time < end_time and sample_count < 20000:  # Increased limit for more data
        # Find current price
        current_idx = np.searchsorted(timestamps_array, np.datetime64(current_time))
        if current_idx >= len(ticks_df):
            break
            
        current_price = prices_array[current_idx]
        
        # Find price 1 second later
        future_time = current_time + timedelta(seconds=1)
        future_idx = np.searchsorted(timestamps_array, np.datetime64(future_time))
        
        if future_idx >= len(ticks_df):
            break
            
        future_price = prices_array[future_idx]
        
        # Calculate label
        price_change = (future_price - current_price) / current_price
        if abs(price_change) < 0.0001:  # FLAT threshold
            label = 0
        elif price_change > 0:
            label = 1  # UP
        else:
            label = -1  # DOWN
        
        # Extract features
        features = feature_extractor.extract_features(ticks_df, current_time)
        features_list.append(features)
        labels.append(label)
        timestamps.append(current_time)
        
        current_time += timedelta(seconds=sample_interval_seconds)
        sample_count += 1
        
        if sample_count % 500 == 0:
            print(f"  Processed {sample_count} samples...")
    
    features_df = pd.DataFrame(features_list)
    labels_array = np.array(labels)
    timestamps_array = np.array(timestamps)
    
    print(f"Built dataset with {len(features_df)} samples")
    print(f"Label distribution: UP={np.sum(labels_array == 1)}, DOWN={np.sum(labels_array == -1)}, FLAT={np.sum(labels_array == 0)}")
    
    return features_df, labels_array, timestamps_array


def train_and_evaluate(features_df: pd.DataFrame, labels: np.ndarray, timestamps: np.ndarray):
    """Train model and evaluate."""
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available")
        return
        
    # Remove FLAT samples for directional prediction
    directional_mask = labels != 0
    features_directional = features_df[directional_mask]
    labels_directional = labels[directional_mask]
    timestamps_directional = timestamps[directional_mask]
    
    print(f"\nDirectional samples: {len(features_directional)}")
    print(f"UP: {np.sum(labels_directional == 1)}, DOWN: {np.sum(labels_directional == -1)}")
    
    # Convert labels to binary
    y_binary = (labels_directional == 1).astype(int)
    
    # Chronological split
    n_samples = len(features_directional)
    train_size = int(0.6 * n_samples)
    val_size = int(0.2 * n_samples)
    
    X_train = features_directional.iloc[:train_size]
    y_train = y_binary[:train_size]
    
    X_val = features_directional.iloc[train_size:train_size+val_size]
    y_val = y_binary[train_size:train_size+val_size]
    
    X_test = features_directional.iloc[train_size+val_size:]
    y_test = y_binary[train_size+val_size:]
    
    print(f"\nTrain: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)
    
    # Train ensemble
    models = {
        'rf': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
        'gb': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5),
        'et': ExtraTreesClassifier(n_estimators=100, random_state=42, max_depth=10),
        'hgb': HistGradientBoostingClassifier(max_iter=100, random_state=42)
    }
    
    print("\nTraining models...")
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
    
    # Optimize threshold on validation
    print("\nOptimizing threshold on validation...")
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
    print("FINAL RESULTS (DIRECT 1-SECOND PREDICTION)")
    print(f"{'='*80}")
    print(f"Test DA: {test_da:.2%}")
    print(f"Coverage: 100.00%")
    print(f"Correct: {correct}")
    print(f"Total: {total}")
    print(f"Threshold: {best_threshold:.3f}")
    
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
        'timestamp': datetime.now().isoformat()
    }
    
    with open(results_dir / "DIRECT_1S_RESULTS.json", 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"\nResults saved to {results_dir}")


def main():
    """Main function."""
    print("=" * 80)
    print("DIRECT 1-SECOND DIRECTIONAL PREDICTION (CANONICAL DATA)")
    print("=" * 80)
    
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available. Exiting.")
        return
        
    # Load more data for better statistics
    loader = CanonicalDataLoader()
    ticks_df = loader.load_all_ticks(max_files=100, year_filter=2025)  # Use more 2025 data
    
    if ticks_df.empty:
        print("No tick data loaded. Exiting.")
        return
        
    # Build dataset with smaller interval for more samples
    features_df, labels, timestamps = build_prediction_dataset(ticks_df, sample_interval_seconds=5)
    
    if len(features_df) == 0:
        print("No features extracted. Exiting.")
        return
        
    # Train and evaluate
    train_and_evaluate(features_df, labels, timestamps)


if __name__ == "__main__":
    main()
