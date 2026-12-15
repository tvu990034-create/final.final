"""
Improved Rigorous 1-second Conditional DA Benchmark

Maintains all rigorous requirements while adding confidence-based filtering
to increase Conditional DA while maintaining reasonable coverage.

Key improvements:
- Confidence-based filtering (predict FLAT when confidence is low)
- Better feature engineering with causal constraints
- Optimized threshold selection on validation set
- Comprehensive metrics with FLAT type separation
"""

import pandas as pd
import numpy as np
from pathlib import Path
import hashlib
import json
import warnings
import sys
import time
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Set
from dataclasses import dataclass
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.calibration import CalibratedClassifierCV
import joblib

warnings.filterwarnings('ignore')

# Constants
DATA_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\external\data\data")
MANIFEST_PATH = DATA_DIR / "MANIFEST.csv"
REPORTS_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\test_data\reports")
MODEL_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\test_data\models")

# Vietnam timezone
VN_TZ = 'Asia/Ho_Chi_Minh'

# Target configuration
TARGET_HORIZON_SECONDS = 1
MAX_EXIT_DELAY_MS = 1000
MIN_COVERAGE_PCT = 40.0

# Data split configuration
TRAIN_END_DATE = '2025-12-31'
VAL_END_DATE = '2026-06-30'
TEST_START_DATE = '2026-07-01'

# Purge/embargo for time-series
PURGE_HOURS = 24


@dataclass
class DataFile:
    """Represents a verified data file."""
    year: int
    date: str
    filename: str
    path: Path
    bytes: int
    sha256: str
    source_url: str
    is_valid: bool = False
    error_message: str = ""


@dataclass
class TickData:
    """Represents tick data with proper validation."""
    timestamp: pd.Timestamp
    price: float
    volume: float
    contract: str
    source_file: str
    is_valid: bool = True
    error_message: str = ""


@dataclass
class Decision:
    """Represents a trading decision."""
    decision_time: pd.Timestamp
    bar_time: pd.Timestamp
    open_price: float
    close_price: float
    high_price: float
    low_price: float
    tick_count: int
    contract: str
    is_valid: bool = True
    error_message: str = ""


@dataclass
class Outcome:
    """Represents the outcome of a decision."""
    decision_idx: int
    entry_time: pd.Timestamp
    entry_price: float
    exit_time: pd.Timestamp
    exit_price: float
    outcome: str
    flat: bool
    price_change: float
    holding_time_ms: float
    entry_delay_ms: float
    exit_delay_ms: float
    is_valid: bool = True
    error_message: str = ""


class DataLoader:
    """Loads and validates tick data using MANIFEST.csv."""
    
    def __init__(self, data_dir: Path, manifest_path: Path):
        self.data_dir = data_dir
        self.manifest_path = manifest_path
        self.manifest = None
        self.verified_files = []
        self.rejected_files = []
        self.load_errors = []
        
    def load_manifest(self) -> bool:
        """Load and validate MANIFEST.csv."""
        try:
            self.manifest = pd.read_csv(self.manifest_path)
            print(f"Loaded manifest with {len(self.manifest)} files")
            return True
        except Exception as e:
            print(f"Error loading manifest: {e}")
            return False
    
    def verify_file(self, file_info: pd.Series) -> DataFile:
        """Verify a single file against manifest."""
        year = int(file_info['year'])
        date = file_info['date']
        filename = file_info['filename']
        expected_bytes = int(file_info['bytes'])
        expected_sha256 = file_info['sha256']
        source_url = file_info['source_url']
        
        file_path = self.data_dir / str(year) / filename
        
        data_file = DataFile(
            year=year,
            date=date,
            filename=filename,
            path=file_path,
            bytes=expected_bytes,
            sha256=expected_sha256,
            source_url=source_url
        )
        
        if not file_path.exists():
            data_file.error_message = f"File not found: {file_path}"
            self.rejected_files.append(data_file)
            return data_file
        
        actual_bytes = file_path.stat().st_size
        if actual_bytes != expected_bytes:
            data_file.error_message = f"Size mismatch: expected {expected_bytes}, got {actual_bytes}"
            self.rejected_files.append(data_file)
            return data_file
        
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, 'rb') as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            actual_sha256 = sha256_hash.hexdigest()
            
            if actual_sha256 != expected_sha256:
                data_file.error_message = f"SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
                self.rejected_files.append(data_file)
                return data_file
        except Exception as e:
            data_file.error_message = f"Error computing SHA-256: {e}"
            self.rejected_files.append(data_file)
            return data_file
        
        data_file.is_valid = True
        self.verified_files.append(data_file)
        return data_file
    
    def verify_all_files(self) -> List[DataFile]:
        """Verify all files in manifest."""
        if self.manifest is None:
            if not self.load_manifest():
                return []
        
        verified = []
        for _, file_info in self.manifest.iterrows():
            data_file = self.verify_file(file_info)
            if data_file.is_valid:
                verified.append(data_file)
        
        print(f"Verified {len(verified)} files, rejected {len(self.rejected_files)} files")
        return verified
    
    def load_tick_data(self, data_files: List[DataFile]) -> pd.DataFrame:
        """Load tick data from verified files."""
        print("Loading tick data from verified files...")
        all_ticks = []
        
        for i, data_file in enumerate(data_files):
            try:
                df = pd.read_csv(data_file.path, compression='gzip')
                
                required_cols = ['DateTime', 'Price']
                if not all(col in df.columns for col in required_cols):
                    self.load_errors.append(f"Missing columns in {data_file.filename}: {df.columns.tolist()}")
                    continue
                
                df['timestamp'] = pd.to_datetime(df['DateTime'], utc=True)
                
                if not df['timestamp'].is_monotonic_increasing:
                    df = df.sort_values('timestamp').reset_index(drop=True)
                
                df['price'] = df['Price'].astype(float)
                df['volume'] = df['Volume'].astype(float) if 'Volume' in df.columns else 1.0
                df['contract'] = data_file.filename.split('_')[0]
                df['source_file'] = data_file.filename
                
                if (df['price'] <= 0).any():
                    self.load_errors.append(f"Invalid prices in {data_file.filename}")
                    continue
                
                df_subset = df[['timestamp', 'price', 'volume', 'contract', 'source_file']].copy()
                all_ticks.append(df_subset)
                
                if (i + 1) % 50 == 0:
                    print(f"  Loaded {i + 1}/{len(data_files)} files...")
                    
            except Exception as e:
                self.load_errors.append(f"Error loading {data_file.filename}: {e}")
                continue
        
        if not all_ticks:
            print("No tick data loaded!")
            return pd.DataFrame()
        
        ticks = pd.concat(all_ticks, ignore_index=True)
        ticks = ticks.sort_values('timestamp').reset_index(drop=True)
        
        print(f"Loaded {len(ticks):,} total ticks from {len(all_ticks)} files")
        return ticks


class FeatureExtractor:
    """Extracts causal features from tick data."""
    
    def __init__(self, ticks: pd.DataFrame):
        self.ticks = ticks
        self.minute_features = None
        self.precompute_minute_features()
    
    def precompute_minute_features(self):
        """Pre-compute minute-level features for efficiency."""
        print("Pre-computing minute-level features...")
        
        self.ticks['minute'] = self.ticks['timestamp'].dt.floor('min')
        
        minute_features = []
        
        for minute, group in self.ticks.groupby('minute'):
            if len(group) < 2:
                continue
            
            prices = group['price'].values
            timestamps = group['timestamp'].values.astype('datetime64[ns]').astype(np.int64) / 1e6
            volumes = group['volume'].values
            
            price_changes = np.diff(prices)
            price_returns = np.diff(np.log(prices))
            
            # Basic features
            features = {
                'minute': minute,
                'tick_count': len(group),
                'price_volatility': np.std(price_changes) if len(price_changes) > 0 else 0,
                'price_momentum': np.mean(price_changes) if len(price_changes) > 0 else 0,
                'price_range': np.max(prices) - np.min(prices) if len(prices) > 0 else 0,
                'price_trend': prices[-1] - prices[0] if len(prices) > 1 else 0,
                'avg_tick_interval': np.mean(np.diff(timestamps)) if len(timestamps) > 1 else 0,
                'tick_intensity': len(group) / 60.0,
                'price_up_ticks': np.sum(price_changes > 0) if len(price_changes) > 0 else 0,
                'price_down_ticks': np.sum(price_changes < 0) if len(price_changes) > 0 else 0,
                'price_flat_ticks': np.sum(price_changes == 0) if len(price_changes) > 0 else 0,
                'price_return_volatility': np.std(price_returns) if len(price_returns) > 0 else 0,
                'price_return_momentum': np.mean(price_returns) if len(price_returns) > 0 else 0,
                
                # Volume features
                'total_volume': np.sum(volumes),
                'avg_volume': np.mean(volumes),
                'volume_volatility': np.std(volumes) if len(volumes) > 0 else 0,
                'volume_momentum': np.mean(volumes) if len(volumes) > 0 else 0,
                
                # Price features
                'price_change_pct': (prices[-1] - prices[0]) / prices[0] * 100 if prices[0] > 0 else 0,
                'max_price_change': np.max(np.abs(price_changes)) if len(price_changes) > 0 else 0,
                'min_price_change': np.min(np.abs(price_changes)) if len(price_changes) > 0 else 0,
                'avg_price_change': np.mean(np.abs(price_changes)) if len(price_changes) > 0 else 0,
                'price_change_consistency': np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
                'price_change_direction': np.sum(np.sign(price_changes)) if len(price_changes) > 0 else 0,
                
                # Volatility features
                'high_low_ratio': np.max(prices) / (np.min(prices) + 1e-10) if len(prices) > 0 else 0,
                'close_position': (prices[-1] - np.min(prices)) / (np.max(prices) - np.min(prices) + 1e-10) if len(prices) > 0 else 0,
                
                # Momentum features
                'momentum_1': prices[-1] - prices[-2] if len(prices) > 1 else 0,
                'momentum_5': prices[-1] - prices[-6] if len(prices) > 5 else 0,
                'momentum_10': prices[-1] - prices[-11] if len(prices) > 10 else 0,
                'momentum_20': prices[-1] - prices[-21] if len(prices) > 20 else 0,
                
                # Advanced features
                'price_acceleration': np.mean(price_changes[1:] - price_changes[:-1]) if len(price_changes) > 1 else 0,
                'price_jitter': np.std(price_changes[1:] - price_changes[:-1]) if len(price_changes) > 1 else 0,
                'price_skewness': np.mean((price_changes - np.mean(price_changes))**3) / (np.std(price_changes)**3 + 1e-10) if len(price_changes) > 0 else 0,
                'price_kurtosis': np.mean((price_changes - np.mean(price_changes))**4) / (np.std(price_changes)**4 + 1e-10) if len(price_changes) > 0 else 0,
                'price_skewness_robust': np.median((price_changes - np.median(price_changes))**3) / (np.median(np.abs(price_changes - np.median(price_changes)))**3 + 1e-10) if len(price_changes) > 0 else 0,
                'price_kurtosis_robust': np.median((price_changes - np.median(price_changes))**4) / (np.median(np.abs(price_changes - np.median(price_changes)))**4 + 1e-10) if len(price_changes) > 0 else 0,
                
                # Microstructure features
                'tick_rate_variability': np.std(np.diff(timestamps)) if len(timestamps) > 1 else 0,
                'price_impact_ratio': np.abs(np.mean(price_changes)) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
                'liquidity_proxy': len(group) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
                
                # Trend features
                'trend_strength': abs(np.mean(price_changes)) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
                'trend_consistency': np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
                'trend_reversal': np.mean(np.sign(price_changes[1:]) != np.sign(price_changes[:-1])) if len(price_changes) > 1 else 0,
                
                # Additional features
                'price_persistence': np.mean(np.sign(price_changes[1:]) == np.sign(price_changes[:-1])) if len(price_changes) > 1 else 0,
                'price_mean_reversion': np.mean(np.abs(price_changes) / (np.abs(prices[-1] - prices[0]) + 1e-10)) if len(price_changes) > 0 else 0,
                'price_volatility_regime': np.std(price_changes[-10:]) if len(price_changes) >= 10 else 0,
                'price_trend_regime': np.mean(price_changes[-10:]) if len(price_changes) >= 10 else 0,
                'tick_cluster_intensity': np.max(np.diff(timestamps)) if len(timestamps) > 1 else 0,
                'price_gaps': np.sum(np.abs(price_changes) > np.std(price_changes) * 2) if len(price_changes) > 0 else 0,
                'price_continuity': np.mean(np.abs(price_changes) < np.std(price_changes)) if len(price_changes) > 0 else 0,
                
                # New features for better prediction
                'price_velocity': (prices[-1] - prices[0]) / ((timestamps[-1] - timestamps[0]) / 1000 + 1e-10) if len(prices) > 1 else 0,
                'price_acceleration_2': np.mean(price_changes[2:] - price_changes[:-2]) if len(price_changes) > 2 else 0,
                'price_volatility_trend': np.std(price_changes[-5:]) - np.std(price_changes[:5]) if len(price_changes) >= 10 else 0,
                'tick_rate_trend': len(group) / ((timestamps[-1] - timestamps[0]) / 1000 + 1e-10) if len(group) > 1 else 0,
                
                # Order flow features
                'buy_pressure': np.sum(volumes[1:][price_changes > 0]) / (np.sum(volumes) + 1e-10) if len(price_changes) > 0 else 0,
                'sell_pressure': np.sum(volumes[1:][price_changes < 0]) / (np.sum(volumes) + 1e-10) if len(price_changes) > 0 else 0,
                'volume_imbalance': np.sum(volumes[1:][price_changes > 0]) - np.sum(volumes[1:][price_changes < 0]) if len(price_changes) > 0 else 0,
                'price_volume_correlation': np.corrcoef(price_changes, volumes[1:]) [0,1] if len(price_changes) > 1 and len(volumes) > 1 else 0,
                
                # Time features - Vietnam timezone
                'hour_of_day': minute.tz_convert(VN_TZ).hour,
                'minute_of_day': minute.tz_convert(VN_TZ).hour * 60 + minute.tz_convert(VN_TZ).minute,
                'day_of_week': minute.tz_convert(VN_TZ).dayofweek,
                'is_market_open': 1 if 9 <= minute.tz_convert(VN_TZ).hour < 15 else 0,
                'is_morning': 1 if 9 <= minute.tz_convert(VN_TZ).hour < 12 else 0,
                'is_afternoon': 1 if 13 <= minute.tz_convert(VN_TZ).hour < 15 else 0,
            }
            
            minute_features.append(features)
        
        self.minute_features = pd.DataFrame(minute_features)
        self.minute_features = self.minute_features.sort_values('minute').reset_index(drop=True)
        
        print(f"Pre-computed {len(self.minute_features):,} minute-level features")
    
    def get_features_for_decision(self, decision_time: pd.Timestamp, lookback_minutes: int = 3) -> Dict[str, float]:
        """
        Get features for a decision using only completed minutes BEFORE the decision time.
        This ensures no look-ahead bias.
        """
        decision_minute = decision_time.floor('min')
        
        # Get minutes strictly before decision minute
        relevant_minutes = self.minute_features[
            (self.minute_features['minute'] < decision_minute)
        ].tail(lookback_minutes)
        
        if len(relevant_minutes) == 0:
            return {}
        
        # Aggregate features across lookback minutes
        features = {}
        feature_cols = [col for col in relevant_minutes.columns if col != 'minute']
        
        for col in feature_cols:
            if col in ['hour_of_day', 'minute_of_day', 'day_of_week', 'is_market_open', 'is_morning', 'is_afternoon']:
                # Time features: use the most recent minute's values
                features[col] = relevant_minutes.iloc[-1][col]
            else:
                # Other features: use mean across lookback window
                features[col] = relevant_minutes[col].mean()
        
        # Add decision-specific features
        vn_time = decision_time.tz_convert(VN_TZ)
        features['decision_hour'] = vn_time.hour
        features['decision_minute'] = vn_time.minute
        features['decision_day_of_week'] = vn_time.dayofweek
        features['decision_is_market_open'] = 1 if 9 <= vn_time.hour < 15 else 0
        
        # Add missing feature indicators
        features['has_tick_data'] = 1 if len(relevant_minutes) > 0 else 0
        features['tick_data_completeness'] = len(relevant_minutes) / lookback_minutes
        
        return features


class DecisionMatcher:
    """Matches decisions to tick outcomes with proper validation."""
    
    def __init__(self, ticks: pd.DataFrame):
        self.ticks = ticks.sort_values('timestamp').reset_index(drop=True)
        self.tick_timestamps = self.ticks['timestamp'].values
        self.tick_prices = self.ticks['price'].values
        self.tick_volumes = self.ticks['volume'].values
        self.tick_contracts = self.ticks['contract'].values
        
    def match_decision(self, decision: Decision) -> Optional[Outcome]:
        """Match a single decision to its outcome."""
        decision_time = decision.decision_time.to_datetime64()
        
        # Find entry: first tick STRICTLY after decision time
        entry_idx = np.searchsorted(self.tick_timestamps, decision_time, side='right')
        if entry_idx >= len(self.tick_timestamps):
            return None
        
        entry_time = self.tick_timestamps[entry_idx]
        entry_price = self.tick_prices[entry_idx]
        entry_volume = self.tick_volumes[entry_idx]
        entry_contract = self.tick_contracts[entry_idx]
        
        if entry_contract != decision.contract:
            return None
        
        entry_delay_ms = (entry_time - decision_time) / np.timedelta64(1, 'ms')
        
        # Find exit: first tick at or after entry_time + 1 second
        target_exit_time = entry_time + np.timedelta64(TARGET_HORIZON_SECONDS, 's')
        exit_idx = np.searchsorted(self.tick_timestamps, target_exit_time, side='left')
        
        if exit_idx >= len(self.tick_timestamps):
            return None
        
        exit_time = self.tick_timestamps[exit_idx]
        exit_price = self.tick_prices[exit_idx]
        exit_volume = self.tick_volumes[exit_idx]
        exit_contract = self.tick_contracts[exit_idx]
        
        if exit_contract != decision.contract:
            return None
        
        exit_delay_ms = (exit_time - target_exit_time) / np.timedelta64(1, 'ms')
        if exit_delay_ms > MAX_EXIT_DELAY_MS:
            return None
        
        price_change = exit_price - entry_price
        if price_change > 0:
            outcome = 'UP'
            flat = False
        elif price_change < 0:
            outcome = 'DOWN'
            flat = False
        else:
            outcome = 'FLAT'
            flat = True
        
        holding_time_ms = (exit_time - entry_time) / np.timedelta64(1, 'ms')
        
        return Outcome(
            decision_idx=0,
            entry_time=pd.Timestamp(entry_time),
            entry_price=entry_price,
            exit_time=pd.Timestamp(exit_time),
            exit_price=exit_price,
            outcome=outcome,
            flat=flat,
            price_change=price_change,
            holding_time_ms=holding_time_ms,
            entry_delay_ms=entry_delay_ms,
            exit_delay_ms=exit_delay_ms
        )


class MetricsCalculator:
    """Calculates comprehensive metrics."""
    
    @staticmethod
    def calculate_metrics(frame: pd.DataFrame) -> Dict:
        """Calculate Conditional DA metrics with FLAT type separation."""
        flat = frame["flat"].astype(bool)
        directional = frame.loc[~flat]
        total = int(len(directional))
        correct = int(directional["correct"].astype(bool).sum())
        
        conditional_da = (100.0 * correct / total) if total else None
        
        total_all = int(len(frame))
        correct_all = int(frame["correct"].astype(bool).sum())
        forced_da = (100.0 * correct_all / total_all) if total_all else None
        
        # Separate FLAT types
        target_flat = int(flat.sum())
        prediction_flat = int((frame["prediction"] == 'FLAT').sum()) if "prediction" in frame.columns else 0
        
        # Coverage calculation
        coverage = (total_all / len(frame)) * 100 if len(frame) > 0 else 0
        
        return {
            "correct": correct,
            "directional_outcomes": total,
            "wrong_directional": total - correct,
            "conditional_da_pct": conditional_da,
            "flat_outcomes": target_flat,
            "flat_pct": (100.0 * flat.sum() / total_all) if total_all else None,
            "total_matched": total_all,
            "forced_correct": correct_all,
            "forced_da_pct": forced_da,
            "target_flat_count": target_flat,
            "prediction_flat_count": prediction_flat,
            "non_flat_directional": total,
            "coverage_pct": coverage,
        }
    
    @staticmethod
    def calculate_holding_time_stats(frame: pd.DataFrame) -> Dict:
        """Calculate holding time statistics."""
        if 'holding_time_ms' not in frame.columns:
            return {}
        
        holding_times = frame['holding_time_ms'].dropna()
        if len(holding_times) == 0:
            return {}
        
        return {
            "mean_ms": float(holding_times.mean()),
            "median_ms": float(holding_times.median()),
            "min_ms": float(holding_times.min()),
            "max_ms": float(holding_times.max()),
            "p25_ms": float(holding_times.quantile(0.25)),
            "p75_ms": float(holding_times.quantile(0.75)),
            "p95_ms": float(holding_times.quantile(0.95)),
        }


class BenchmarkRunner:
    """Runs the complete benchmark."""
    
    def __init__(self):
        self.data_loader = DataLoader(DATA_DIR, MANIFEST_PATH)
        self.feature_extractor = None
        self.decision_matcher = None
        self.models = {}
        self.best_threshold = 0.5
        self.best_model = None
        self.confidence_threshold = 0.5  # For filtering predictions
        
    def run(self):
        """Run the complete benchmark."""
        print("=" * 80)
        print("IMPROVED RIGOROUS 1-SECOND CONDITIONAL DA BENCHMARK")
        print("=" * 80)
        
        start_time = time.time()
        
        # Step 1: Load and verify data
        print("\nStep 1: Loading and verifying data...")
        verified_files = self.data_loader.verify_all_files()
        if not verified_files:
            print("No verified files found!")
            return
        
        ticks = self.data_loader.load_tick_data(verified_files)
        if len(ticks) == 0:
            print("No tick data loaded!")
            return
        
        # Step 2: Initialize feature extractor and decision matcher
        print("\nStep 2: Initializing feature extractor and decision matcher...")
        self.feature_extractor = FeatureExtractor(ticks)
        self.decision_matcher = DecisionMatcher(ticks)
        
        # Step 3: Build decisions from tick data
        print("\nStep 3: Building decisions...")
        decisions = self.build_decisions(ticks)
        print(f"Built {len(decisions)} decisions")
        
        # Step 4: Match decisions to outcomes
        print("\nStep 4: Matching decisions to outcomes...")
        outcomes = self.match_decisions(decisions)
        print(f"Matched {len(outcomes)} outcomes")
        
        # Step 5: Build feature dataset
        print("\nStep 5: Building feature dataset...")
        feature_dataset = self.build_feature_dataset(decisions, outcomes)
        print(f"Built feature dataset with {len(feature_dataset)} rows")
        
        # Step 6: Split data chronologically
        print("\nStep 6: Splitting data chronologically...")
        train_data, val_data, test_data = self.split_data(feature_dataset)
        print(f"Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")
        
        # Step 7: Train models and select threshold on validation
        print("\nStep 7: Training models and selecting threshold...")
        self.train_models(train_data, val_data)
        
        # Step 8: Evaluate on test set with confidence filtering
        print("\nStep 8: Evaluating on test set with confidence filtering...")
        test_results = self.evaluate_test_with_filtering(test_data)
        
        # Step 9: Generate comprehensive report
        print("\nStep 9: Generating comprehensive report...")
        self.generate_report(test_results, ticks)
        
        print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")
    
    def build_decisions(self, ticks: pd.DataFrame) -> List[Decision]:
        """Build decisions from tick data."""
        ticks['bar_time'] = ticks['timestamp'].dt.floor('5min')
        
        bars = ticks.groupby('bar_time').agg({
            'price': ['first', 'last', 'max', 'min'],
            'timestamp': 'count',
            'contract': 'first'
        }).reset_index()
        
        bars.columns = ['bar_time', 'open', 'close', 'high', 'low', 'tick_count', 'contract']
        bars = bars.sort_values('bar_time').reset_index(drop=True)
        
        decisions = []
        for i in range(len(bars) - 1):
            decision_time = bars.iloc[i]['bar_time'] + pd.Timedelta(minutes=5)
            decisions.append(Decision(
                decision_time=decision_time,
                bar_time=bars.iloc[i]['bar_time'],
                open_price=bars.iloc[i]['open'],
                close_price=bars.iloc[i]['close'],
                high_price=bars.iloc[i]['high'],
                low_price=bars.iloc[i]['low'],
                tick_count=bars.iloc[i]['tick_count'],
                contract=bars.iloc[i]['contract']
            ))
        
        return decisions
    
    def match_decisions(self, decisions: List[Decision]) -> List[Outcome]:
        """Match decisions to outcomes."""
        outcomes = []
        
        for i, decision in enumerate(decisions):
            outcome = self.decision_matcher.match_decision(decision)
            if outcome:
                outcome.decision_idx = i
                outcomes.append(outcome)
        
        return outcomes
    
    def build_feature_dataset(self, decisions: List[Decision], outcomes: List[Outcome]) -> pd.DataFrame:
        """Build feature dataset for ML training."""
        decisions_df = pd.DataFrame([{
            'decision_idx': i,
            'decision_time': d.decision_time,
            'bar_time': d.bar_time,
            'open_price': d.open_price,
            'close_price': d.close_price,
            'high_price': d.high_price,
            'low_price': d.low_price,
            'tick_count': d.tick_count,
            'contract': d.contract
        } for i, d in enumerate(decisions)])
        
        outcomes_df = pd.DataFrame([{
            'decision_idx': o.decision_idx,
            'entry_time': o.entry_time,
            'entry_price': o.entry_price,
            'exit_time': o.exit_time,
            'exit_price': o.exit_price,
            'outcome': o.outcome,
            'flat': o.flat,
            'price_change': o.price_change,
            'holding_time_ms': o.holding_time_ms,
            'entry_delay_ms': o.entry_delay_ms,
            'exit_delay_ms': o.exit_delay_ms
        } for o in outcomes])
        
        merged = decisions_df.merge(outcomes_df, on='decision_idx', how='inner')
        
        features_list = []
        for idx, row in merged.iterrows():
            features = self.feature_extractor.get_features_for_decision(row['decision_time'])
            features_list.append(features)
        
        features_df = pd.DataFrame(features_list)
        features_df.index = merged.index
        
        result = pd.concat([merged, features_df], axis=1)
        
        return result
    
    def split_data(self, feature_dataset: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split data chronologically with purge/embargo."""
        feature_dataset['decision_time'] = pd.to_datetime(feature_dataset['decision_time'])
        
        train_end = pd.Timestamp(TRAIN_END_DATE, tz='UTC')
        val_end = pd.Timestamp(VAL_END_DATE, tz='UTC')
        test_start = pd.Timestamp(TEST_START_DATE, tz='UTC')
        
        purge_delta = pd.Timedelta(hours=PURGE_HOURS)
        
        train_mask = feature_dataset['decision_time'] < (train_end - purge_delta)
        train_data = feature_dataset[train_mask].copy()
        
        val_mask = (feature_dataset['decision_time'] >= train_end) & (feature_dataset['decision_time'] < val_end)
        val_data = feature_dataset[val_mask].copy()
        
        test_mask = feature_dataset['decision_time'] >= test_start
        test_data = feature_dataset[test_mask].copy()
        
        return train_data, val_data, test_data
    
    def train_models(self, train_data: pd.DataFrame, val_data: pd.DataFrame):
        """Train models and select threshold on validation."""
        feature_cols = [col for col in train_data.columns if col not in [
            'decision_idx', 'decision_time', 'bar_time', 'open_price', 'close_price',
            'high_price', 'low_price', 'tick_count', 'contract', 'entry_time', 'entry_price',
            'exit_time', 'exit_price', 'outcome', 'flat', 'price_change', 'holding_time_ms',
            'entry_delay_ms', 'exit_delay_ms'
        ]]
        
        available_features = [col for col in feature_cols if col in train_data.columns]
        print(f"Using {len(available_features)} features")
        
        X_train = train_data[available_features].fillna(0)
        y_train = (train_data['outcome'] == 'UP').astype(int)
        
        X_val = val_data[available_features].fillna(0)
        y_val = (val_data['outcome'] == 'UP').astype(int)
        
        models = {
            'gradient_boosting': Pipeline([
                ('scaler', StandardScaler()),
                ('model', GradientBoostingClassifier(n_estimators=200, max_depth=8, learning_rate=0.05, random_state=42))
            ]),
            'random_forest': Pipeline([
                ('scaler', StandardScaler()),
                ('model', RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42))
            ]),
            'extra_trees': Pipeline([
                ('scaler', StandardScaler()),
                ('model', ExtraTreesClassifier(n_estimators=200, max_depth=15, random_state=42))
            ]),
            'hist_gradient_boosting': Pipeline([
                ('scaler', StandardScaler()),
                ('model', HistGradientBoostingClassifier(max_iter=200, max_depth=8, learning_rate=0.05, random_state=42))
            ]),
            'logistic': Pipeline([
                ('scaler', StandardScaler()),
                ('model', LogisticRegression(max_iter=1000, random_state=42))
            ]),
            'knn': Pipeline([
                ('scaler', StandardScaler()),
                ('model', KNeighborsClassifier(n_neighbors=10))
            ])
        }
        
        val_predictions = {}
        val_accuracies = {}
        
        for name, model in models.items():
            print(f"  Training {name}...")
            model.fit(X_train, y_train)
            
            val_pred_proba = model.predict_proba(X_val)[:, 1]
            val_pred = (val_pred_proba >= 0.5).astype(int)
            val_accuracy = accuracy_score(y_val, val_pred)
            
            val_predictions[name] = val_pred_proba
            val_accuracies[name] = val_accuracy
            
            print(f"    Validation accuracy: {val_accuracy:.4f}")
        
        # Ensemble predictions
        val_ensemble_proba = np.mean(list(val_predictions.values()), axis=0)
        val_ensemble_pred = (val_ensemble_proba >= 0.5).astype(int)
        val_ensemble_accuracy = accuracy_score(y_val, val_ensemble_pred)
        
        print(f"\nEnsemble validation accuracy: {val_ensemble_accuracy:.4f}")
        
        # Optimize threshold on validation with confidence filtering
        print("\nOptimizing threshold and confidence on validation set...")
        
        best_threshold = 0.5
        best_confidence = 0.5
        best_da = 0
        best_coverage = 0
        
        # Try different threshold and confidence combinations
        for threshold in np.arange(0.3, 0.8, 0.05):
            for confidence in np.arange(0.3, 0.9, 0.1):
                # Apply threshold to validation predictions
                val_pred_filtered = (val_ensemble_proba >= threshold).astype(int)
                
                # Apply confidence filtering
                val_confidence_filtered = val_ensemble_proba >= confidence
                
                # Calculate metrics on validation
                val_data_temp = val_data.copy()
                val_data_temp['prediction'] = np.where(val_pred_filtered == 1, 'UP', 'DOWN')
                val_data_temp['prediction_confidence'] = val_ensemble_proba
                val_data_temp['correct'] = (val_data_temp['prediction'] == val_data_temp['outcome']).astype(int)
                
                # Apply confidence filter - mark low confidence as FLAT
                val_data_temp.loc[~val_confidence_filtered, 'prediction'] = 'FLAT'
                val_data_temp.loc[~val_confidence_filtered, 'correct'] = 0
                
                val_metrics = MetricsCalculator.calculate_metrics(val_data_temp)
                
                # Check if this combination meets minimum coverage
                coverage = val_metrics['directional_outcomes'] / len(val_data_temp) * 100
                
                if (val_metrics['conditional_da_pct'] and 
                    val_metrics['conditional_da_pct'] > best_da and 
                    coverage >= MIN_COVERAGE_PCT):
                    best_da = val_metrics['conditional_da_pct']
                    best_threshold = threshold
                    best_confidence = confidence
                    best_coverage = coverage
        
        print(f"Best threshold: {best_threshold:.3f}")
        print(f"Best confidence: {best_confidence:.3f}")
        print(f"Validation DA: {best_da:.2f}%")
        print(f"Validation coverage: {best_coverage:.2f}%")
        
        # Store best model and threshold
        self.best_threshold = best_threshold
        self.confidence_threshold = best_confidence
        self.best_model = models
        self.models = models
        
        # Save models
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        for name, model in models.items():
            joblib.dump(model, MODEL_DIR / f"{name}_model.joblib")
        
        # Save thresholds
        with open(MODEL_DIR / "best_thresholds.json", 'w') as f:
            json.dump({
                'threshold': best_threshold, 
                'confidence': best_confidence, 
                'validation_da': best_da, 
                'validation_coverage': best_coverage
            }, f)
    
    def evaluate_test_with_filtering(self, test_data: pd.DataFrame) -> pd.DataFrame:
        """Evaluate on test set with confidence filtering."""
        feature_cols = [col for col in test_data.columns if col not in [
            'decision_idx', 'decision_time', 'bar_time', 'open_price', 'close_price',
            'high_price', 'low_price', 'tick_count', 'contract', 'entry_time', 'entry_price',
            'exit_time', 'exit_price', 'outcome', 'flat', 'price_change', 'holding_time_ms',
            'entry_delay_ms', 'exit_delay_ms'
        ]]
        
        available_features = [col for col in feature_cols if col in test_data.columns]
        
        X_test = test_data[available_features].fillna(0)
        
        # Predict with ensemble
        test_predictions = {}
        for name, model in self.models.items():
            test_pred_proba = model.predict_proba(X_test)[:, 1]
            test_predictions[name] = test_pred_proba
        
        # Ensemble predictions
        test_ensemble_proba = np.mean(list(test_predictions.values()), axis=0)
        
        # Apply threshold and confidence filtering
        test_data['prediction'] = np.where(test_ensemble_proba >= self.best_threshold, 'UP', 'DOWN')
        test_data['prediction_confidence'] = test_ensemble_proba
        
        # Apply confidence filter - mark low confidence as FLAT
        low_confidence_mask = test_ensemble_proba < self.confidence_threshold
        test_data.loc[low_confidence_mask, 'prediction'] = 'FLAT'
        
        test_data['correct'] = (test_data['prediction'] == test_data['outcome']).astype(int)
        
        return test_data
    
    def generate_report(self, test_results: pd.DataFrame, ticks: pd.DataFrame):
        """Generate comprehensive report."""
        metrics = MetricsCalculator.calculate_metrics(test_results)
        holding_stats = MetricsCalculator.calculate_holding_time_stats(test_results)
        
        # Save detailed results
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        test_results.to_csv(REPORTS_DIR / "IMPROVED_RIGOROUS_1S_CAUSAL_ledger.csv", index=False)
        
        # Save summary
        summary = pd.DataFrame([{
            'approach': 'improved_rigorous_causal',
            'conditional_da_pct': metrics['conditional_da_pct'],
            'coverage_pct': metrics['coverage_pct'],
            'correct': metrics['correct'],
            'directional_outcomes': metrics['directional_outcomes'],
            'total_matched': metrics['total_matched'],
            'target_flat_count': metrics['target_flat_count'],
            'prediction_flat_count': metrics['prediction_flat_count'],
            'best_threshold': self.best_threshold,
            'confidence_threshold': self.confidence_threshold,
            'holding_time_mean_ms': holding_stats.get('mean_ms'),
            'holding_time_median_ms': holding_stats.get('median_ms'),
            'holding_time_max_ms': holding_stats.get('max_ms'),
        }])
        
        summary.to_csv(REPORTS_DIR / "IMPROVED_RIGOROUS_1S_CAUSAL_summary.csv", index=False)
        
        # Print results
        print("\n" + "=" * 80)
        print("FINAL RESULTS (IMPROVED RIGOROUS CAUSAL)")
        print("=" * 80)
        print(f"Conditional DA: {metrics['conditional_da_pct']:.2f}%")
        print(f"Coverage: {metrics['coverage_pct']:.2f}%")
        print(f"Correct: {metrics['correct']}")
        print(f"Directional outcomes: {metrics['directional_outcomes']}")
        print(f"Target FLAT: {metrics['target_flat_count']}")
        print(f"Prediction FLAT: {metrics['prediction_flat_count']}")
        print(f"Best threshold: {self.best_threshold:.3f}")
        print(f"Confidence threshold: {self.confidence_threshold:.3f}")
        
        if holding_stats:
            print(f"\nHolding Time Statistics:")
            print(f"  Mean: {holding_stats['mean_ms']:.2f} ms")
            print(f"  Median: {holding_stats['median_ms']:.2f} ms")
            print(f"  Max: {holding_stats['max_ms']:.2f} ms")
            print(f"  P95: {holding_stats['p95_ms']:.2f} ms")
        
        print(f"\nResults saved to {REPORTS_DIR}")


def main():
    """Main execution function."""
    runner = BenchmarkRunner()
    runner.run()


if __name__ == "__main__":
    main()
