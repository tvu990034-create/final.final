#!/usr/bin/env python3
"""
Direct 1-second directional prediction using tick data.
This approach bypasses the engine entirely and tries to predict
1-second price direction directly from market microstructure features.
"""

import sys
import os
import hashlib
from pathlib import Path
from datetime import datetime, timedelta
from collections import defaultdict
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import json
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.calibration import CalibratedClassifierCV
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("Warning: scikit-learn not available")


class TickDataLoader:
    """Load and verify tick data from manifest."""
    
    def __init__(self, data_dir: str = "external/data"):
        self.data_dir = Path(data_dir)
        self.manifest_path = self.data_dir / "data" / "MANIFEST.csv"
        self.manifest = None
        self.file_hashes = {}
        
    def load_manifest(self) -> pd.DataFrame:
        """Load and verify manifest."""
        print("Loading manifest...")
        self.manifest = pd.read_csv(self.manifest_path)
        print(f"Loaded manifest with {len(self.manifest)} files")
        return self.manifest
        
    def verify_file_hash(self, file_path: Path, expected_hash: str) -> bool:
        """Verify SHA-256 hash of file."""
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, "rb") as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            return sha256_hash.hexdigest() == expected_hash
        except Exception as e:
            print(f"Error verifying hash for {file_path}: {e}")
            return False
            
    def load_tick_file(self, file_path: Path) -> pd.DataFrame:
        """Load a single tick file."""
        try:
            # Handle .gz files
            if file_path.suffix == '.gz':
                df = pd.read_csv(file_path, compression='gzip')
            else:
                df = pd.read_csv(file_path)
            # Handle different column names
            if 'DateTime' in df.columns:
                df['timestamp'] = pd.to_datetime(df['DateTime'])
            elif 'timestamp' in df.columns:
                df['timestamp'] = pd.to_datetime(df['timestamp'])
            else:
                print(f"No timestamp column found in {file_path}")
                return pd.DataFrame()
                
            if 'Price' in df.columns:
                df['price'] = pd.to_numeric(df['Price'], errors='coerce')
            elif 'price' in df.columns:
                df['price'] = pd.to_numeric(df['price'], errors='coerce')
            else:
                print(f"No price column found in {file_path}")
                return pd.DataFrame()
                
            if 'Volume' in df.columns:
                df['volume'] = pd.to_numeric(df['Volume'], errors='coerce')
            elif 'volume' in df.columns:
                df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
            else:
                df['volume'] = 1.0
                
            # Remove invalid rows
            df = df.dropna(subset=['timestamp', 'price'])
            df = df[df['price'] > 0]
            
            # Sort by timestamp
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            return df[['timestamp', 'price', 'volume']]
            
        except Exception as e:
            print(f"Error loading {file_path}: {e}")
            return pd.DataFrame()
            
    def load_all_ticks(self, max_files: Optional[int] = None) -> pd.DataFrame:
        """Load all tick files from manifest."""
        if self.manifest is None:
            self.load_manifest()
            
        all_ticks = []
        files_to_load = self.manifest.head(max_files) if max_files else self.manifest
        
        print(f"Loading {len(files_to_load)} tick files...")
        
        for idx, row in files_to_load.iterrows():
            if idx % 50 == 0:
                print(f"  Loaded {idx}/{len(files_to_load)} files...")
                
            # Construct path: external/data/data/{year}/{filename}
            file_path = Path("external/data/data") / str(row['year']) / row['filename']
            if not file_path.exists():
                print(f"File not found: {file_path}")
                continue
                
            # Verify hash
            if not self.verify_file_hash(file_path, row['sha256']):
                print(f"Hash mismatch for {file_path}")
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


class TickFeatureExtractor:
    """Extract causal features from tick data."""
    
    def __init__(self, lookback_seconds: int = 60):
        self.lookback_seconds = lookback_seconds
        self.tick_buffer = []
        
    def add_tick(self, timestamp: pd.Timestamp, price: float, volume: float):
        """Add a tick to the buffer."""
        self.tick_buffer.append({
            'timestamp': timestamp,
            'price': price,
            'volume': volume
        })
        
        # Keep only recent ticks
        cutoff = timestamp - timedelta(seconds=self.lookback_seconds)
        self.tick_buffer = [t for t in self.tick_buffer if t['timestamp'] >= cutoff]
        
    def get_features(self, current_time: pd.Timestamp) -> Dict[str, float]:
        """Get features available at current_time."""
        # Filter ticks available at current_time
        available_ticks = [t for t in self.tick_buffer if t['timestamp'] <= current_time]
        
        if len(available_ticks) < 2:
            return self._get_empty_features()
            
        # Convert to arrays
        timestamps = [t['timestamp'] for t in available_ticks]
        prices = [t['price'] for t in available_ticks]
        volumes = [t['volume'] for t in available_ticks]
        
        # Basic price features
        current_price = prices[-1]
        prices_array = np.array(prices)
        volumes_array = np.array(volumes)
        
        # Returns over different windows
        returns_1s = []
        returns_5s = []
        returns_10s = []
        returns_30s = []
        
        for i in range(1, len(prices)):
            time_diff = (timestamps[i] - timestamps[i-1]).total_seconds()
            if time_diff <= 1.0:  # 1-second returns
                returns_1s.append((prices[i] - prices[i-1]) / prices[i-1])
            elif time_diff <= 5.0:  # 5-second returns
                returns_5s.append((prices[i] - prices[i-1]) / prices[i-1])
            elif time_diff <= 10.0:  # 10-second returns
                returns_10s.append((prices[i] - prices[i-1]) / prices[i-1])
            elif time_diff <= 30.0:  # 30-second returns
                returns_30s.append((prices[i] - prices[i-1]) / prices[i-1])
        
        # Calculate features
        features = {}
        
        # Price momentum
        if len(prices) >= 2:
            features['price_change_1s'] = (prices[-1] - prices[-2]) / prices[-2]
            features['price_change_5s'] = (prices[-1] - prices[-6]) / prices[-6] if len(prices) >= 6 else 0
            features['price_change_10s'] = (prices[-1] - prices[-11]) / prices[-11] if len(prices) >= 11 else 0
            features['price_change_30s'] = (prices[-1] - prices[-31]) / prices[-31] if len(prices) >= 31 else 0
        else:
            features['price_change_1s'] = 0
            features['price_change_5s'] = 0
            features['price_change_10s'] = 0
            features['price_change_30s'] = 0
        
        # Volatility
        if len(returns_1s) > 1:
            features['volatility_1s'] = np.std(returns_1s)
            features['volatility_5s'] = np.std(returns_5s) if returns_5s else 0
            features['volatility_10s'] = np.std(returns_10s) if returns_10s else 0
        else:
            features['volatility_1s'] = 0
            features['volatility_5s'] = 0
            features['volatility_10s'] = 0
        
        # Volume features
        if len(volumes) > 1:
            features['volume_mean'] = np.mean(volumes)
            features['volume_std'] = np.std(volumes)
            features['volume_trend'] = np.polyfit(range(len(volumes)), volumes, 1)[0] if len(volumes) >= 2 else 0
        else:
            features['volume_mean'] = 0
            features['volume_std'] = 0
            features['volume_trend'] = 0
        
        # Price range
        features['price_range'] = max(prices) - min(prices)
        features['price_range_pct'] = (max(prices) - min(prices)) / min(prices) if min(prices) > 0 else 0
        
        # Tick frequency
        time_span = (timestamps[-1] - timestamps[0]).total_seconds()
        features['tick_frequency'] = len(timestamps) / time_span if time_span > 0 else 0
        
        # Recent price position
        if len(prices) >= 10:
            recent_prices = prices[-10:]
            features['price_position'] = (current_price - min(recent_prices)) / (max(recent_prices) - min(recent_prices)) if max(recent_prices) > min(recent_prices) else 0.5
        else:
            features['price_position'] = 0.5
        
        # Momentum indicators
        if len(prices) >= 5:
            # Simple moving averages
            sma_3 = np.mean(prices[-3:])
            sma_5 = np.mean(prices[-5:])
            features['sma_ratio'] = sma_3 / sma_5 if sma_5 > 0 else 1.0
            features['price_vs_sma'] = (current_price - sma_5) / sma_5 if sma_5 > 0 else 0
        else:
            features['sma_ratio'] = 1.0
            features['price_vs_sma'] = 0
        
        return features
        
    def _get_empty_features(self) -> Dict[str, float]:
        """Return empty features when insufficient data."""
        return {
            'price_change_1s': 0,
            'price_change_5s': 0,
            'price_change_10s': 0,
            'price_change_30s': 0,
            'volatility_1s': 0,
            'volatility_5s': 0,
            'volatility_10s': 0,
            'volume_mean': 0,
            'volume_std': 0,
            'volume_trend': 0,
            'price_range': 0,
            'price_range_pct': 0,
            'tick_frequency': 0,
            'price_position': 0.5,
            'sma_ratio': 1.0,
            'price_vs_sma': 0
        }


class DirectPredictor:
    """Direct 1-second directional predictor."""
    
    def __init__(self):
        self.model = None
        self.scaler = None
        self.feature_names = None
        self.threshold = 0.5
        
    def prepare_features(self, features_list: List[Dict]) -> pd.DataFrame:
        """Convert feature dictionaries to DataFrame."""
        df = pd.DataFrame(features_list)
        self.feature_names = df.columns.tolist()
        return df
        
    def train(self, X: pd.DataFrame, y: np.ndarray, model_type: str = "ensemble"):
        """Train the prediction model."""
        if not SKLEARN_AVAILABLE:
            raise ImportError("scikit-learn required for training")
            
        # Scale features
        self.scaler = StandardScaler()
        X_scaled = self.scaler.fit_transform(X)
        
        if model_type == "random_forest":
            self.model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10)
        elif model_type == "gradient_boosting":
            self.model = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
        elif model_type == "extra_trees":
            self.model = ExtraTreesClassifier(n_estimators=100, random_state=42, max_depth=10)
        elif model_type == "hist_gradient":
            self.model = HistGradientBoostingClassifier(max_iter=100, random_state=42)
        elif model_type == "logistic":
            self.model = LogisticRegression(random_state=42, max_iter=1000)
        elif model_type == "ensemble":
            # Use ensemble of models
            self.model = {
                'rf': RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10),
                'gb': GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5),
                'et': ExtraTreesClassifier(n_estimators=100, random_state=42, max_depth=10),
                'hgb': HistGradientBoostingClassifier(max_iter=100, random_state=42)
            }
        else:
            raise ValueError(f"Unknown model type: {model_type}")
            
        if model_type == "ensemble":
            # Train each model
            for name, model in self.model.items():
                model.fit(X_scaled, y)
        else:
            self.model.fit(X_scaled, y)
            
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probabilities."""
        X_scaled = self.scaler.transform(X)
        
        if isinstance(self.model, dict):
            # Ensemble prediction
            probas = []
            for name, model in self.model.items():
                proba = model.predict_proba(X_scaled)
                probas.append(proba[:, 1])  # Probability of class 1 (UP)
            return np.mean(probas, axis=0)
        else:
            proba = self.model.predict_proba(X_scaled)
            return proba[:, 1]  # Probability of class 1 (UP)
            
    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        """Predict directions with threshold."""
        proba = self.predict_proba(X)
        predictions = np.where(proba >= threshold, 1, -1)  # 1=UP, -1=DOWN
        return predictions


def build_direct_dataset(ticks_df: pd.DataFrame, sample_interval_seconds: int = 5) -> Tuple[pd.DataFrame, np.ndarray]:
    """Build dataset for direct 1-second prediction."""
    print("Building direct prediction dataset...")
    
    extractor = TickFeatureExtractor(lookback_seconds=60)
    features_list = []
    labels = []
    timestamps = []
    
    # Sample at regular intervals
    start_time = ticks_df['timestamp'].min()
    end_time = ticks_df['timestamp'].max()
    current_time = start_time + timedelta(seconds=60)  # Start after warmup
    
    tick_idx = 0
    total_ticks = len(ticks_df)
    
    while current_time < end_time:
        # Add ticks up to current_time
        while tick_idx < total_ticks and ticks_df.iloc[tick_idx]['timestamp'] <= current_time:
            row = ticks_df.iloc[tick_idx]
            extractor.add_tick(row['timestamp'], row['price'], row['volume'])
            tick_idx += 1
        
        # Get features at current_time
        features = extractor.get_features(current_time)
        features_list.append(features)
        timestamps.append(current_time)
        
        # Get label: price change 1 second later
        future_time = current_time + timedelta(seconds=1)
        
        # Find price at future_time
        future_price = None
        while tick_idx < total_ticks and ticks_df.iloc[tick_idx]['timestamp'] <= future_time:
            row = ticks_df.iloc[tick_idx]
            future_price = row['price']
            tick_idx += 1
        
        if future_price is not None:
            current_price = features.get('price_change_1s', 0)  # This is not the actual price
            # We need the actual current price
            available_ticks = [t for t in extractor.tick_buffer if t['timestamp'] <= current_time]
            if available_ticks:
                current_price = available_ticks[-1]['price']
                price_change = (future_price - current_price) / current_price
                
                if abs(price_change) < 0.0001:  # FLAT threshold
                    labels.append(0)  # FLAT
                elif price_change > 0:
                    labels.append(1)  # UP
                else:
                    labels.append(-1)  # DOWN
            else:
                labels.append(0)  # FLAT if no price
        else:
            labels.append(0)  # FLAT if no future price
        
        current_time += timedelta(seconds=sample_interval_seconds)
        
        if len(features_list) % 1000 == 0:
            print(f"  Processed {len(features_list)} samples...")
    
    features_df = pd.DataFrame(features_list)
    labels_array = np.array(labels)
    timestamps_array = np.array(timestamps)
    
    print(f"Built dataset with {len(features_df)} samples")
    print(f"Label distribution: UP={np.sum(labels_array == 1)}, DOWN={np.sum(labels_array == -1)}, FLAT={np.sum(labels_array == 0)}")
    
    return features_df, labels_array, timestamps_array


def main():
    """Main function for direct 1-second prediction."""
    print("=" * 80)
    print("DIRECT 1-SECOND DIRECTIONAL PREDICTION")
    print("=" * 80)
    
    if not SKLEARN_AVAILABLE:
        print("scikit-learn not available. Exiting.")
        return
        
    # Load data
    loader = TickDataLoader()
    ticks_df = loader.load_all_ticks(max_files=50)  # Use subset for testing
    
    if ticks_df.empty:
        print("No tick data loaded. Exiting.")
        return
        
    # Build dataset
    features_df, labels, timestamps = build_direct_dataset(ticks_df, sample_interval_seconds=5)
    
    if len(features_df) == 0:
        print("No features extracted. Exiting.")
        return
        
    # Remove FLAT samples for directional prediction
    directional_mask = labels != 0
    features_directional = features_df[directional_mask]
    labels_directional = labels[directional_mask]
    timestamps_directional = timestamps[directional_mask]
    
    print(f"Directional samples: {len(features_directional)}")
    print(f"UP: {np.sum(labels_directional == 1)}, DOWN: {np.sum(labels_directional == -1)}")
    
    # Convert labels to binary (1=UP, 0=DOWN)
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
    
    # Train model
    predictor = DirectPredictor()
    
    print("\nTraining ensemble model...")
    predictor.train(X_train, y_train, model_type="ensemble")
    
    # Validation predictions
    val_proba = predictor.predict_proba(X_val)
    val_pred = predictor.predict(X_val, threshold=0.5)
    val_accuracy = accuracy_score(y_val, (val_pred == 1).astype(int))
    
    print(f"Validation accuracy: {val_accuracy:.4f}")
    
    # Optimize threshold on validation
    print("\nOptimizing threshold on validation set...")
    best_threshold = 0.5
    best_da = 0
    best_coverage = 0
    
    for threshold in np.arange(0.3, 0.8, 0.05):
        val_pred = predictor.predict(X_val, threshold=threshold)
        val_binary = (val_pred == 1).astype(int)
        
        # Calculate DA and coverage
        correct = np.sum(val_binary == y_val)
        total = len(y_val)
        da = correct / total if total > 0 else 0
        coverage = 1.0  # All predictions are made
        
        if da > best_da and coverage >= 0.4:
            best_da = da
            best_threshold = threshold
            best_coverage = coverage
    
    print(f"Best threshold: {best_threshold:.3f}")
    print(f"Validation DA: {best_da:.2%}")
    print(f"Validation coverage: {best_coverage:.2%}")
    
    # Test predictions
    test_proba = predictor.predict_proba(X_test)
    test_pred = predictor.predict(X_test, threshold=best_threshold)
    test_binary = (test_pred == 1).astype(int)
    
    # Calculate test metrics
    correct = np.sum(test_binary == y_test)
    total = len(y_test)
    test_da = correct / total if total > 0 else 0
    test_coverage = 1.0
    
    print(f"\n{'='*80}")
    print("FINAL RESULTS (DIRECT 1-SECOND PREDICTION)")
    print(f"{'='*80}")
    print(f"Test DA: {test_da:.2%}")
    print(f"Test Coverage: {test_coverage:.2%}")
    print(f"Correct: {correct}")
    print(f"Total: {total}")
    print(f"Threshold: {best_threshold:.3f}")
    
    # Save results
    results_dir = Path("test_data/reports")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results = {
        'test_da': test_da,
        'test_coverage': test_coverage,
        'correct': int(correct),
        'total': int(total),
        'threshold': best_threshold,
        'validation_da': best_da,
        'validation_coverage': best_coverage,
        'timestamp': datetime.now().isoformat()
    }
    
    with open(results_dir / "DIRECT_1S_PREDICTION_RESULTS.json", 'w') as f:
        json.dump(results, f, indent=2)
        
    print(f"\nResults saved to {results_dir}")


if __name__ == "__main__":
    main()
