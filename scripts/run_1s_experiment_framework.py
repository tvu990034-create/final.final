"""
Comprehensive Experiment Framework for 1-second Conditional DA

Systematically tests different approaches to achieve 70% DA with ≥40% coverage
while maintaining all rigorous requirements.

Key features:
- Modular experiment design
- Proper chronological validation
- Comprehensive metrics tracking
- Experiment ledger for reproducibility
- Statistical analysis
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
from typing import Dict, List, Tuple, Optional, Set, Any
from dataclasses import dataclass, field
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif
from sklearn.model_selection import TimeSeriesSplit
import joblib

warnings.filterwarnings('ignore')

# Constants
DATA_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\external\data\data")
MANIFEST_PATH = DATA_DIR / "MANIFEST.csv"
REPORTS_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\test_data\reports")
MODEL_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\test_data\models")
EXPERIMENT_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\test_data\experiments")

VN_TZ = 'Asia/Ho_Chi_Minh'
TARGET_HORIZON_SECONDS = 1
MAX_EXIT_DELAY_MS = 1000
MIN_COVERAGE_PCT = 40.0
TARGET_DA_PCT = 70.0

TRAIN_END_DATE = '2025-12-31'
VAL_END_DATE = '2026-06-30'
TEST_START_DATE = '2026-07-01'
PURGE_HOURS = 24


@dataclass
class ExperimentResult:
    """Represents the result of an experiment."""
    experiment_id: str
    approach: str
    features: List[str]
    model_config: Dict[str, Any]
    threshold: float
    confidence: float
    conditional_da_pct: float
    coverage_pct: float
    correct: int
    directional_outcomes: int
    total_matched: int
    target_flat_count: int
    prediction_flat_count: int
    holding_time_mean_ms: float
    holding_time_median_ms: float
    holding_time_max_ms: float
    validation_da_pct: float
    validation_coverage_pct: float
    test_da_pct: float
    test_coverage_pct: float
    timestamp: str
    git_commit: str
    notes: str = ""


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
        try:
            self.manifest = pd.read_csv(self.manifest_path)
            print(f"Loaded manifest with {len(self.manifest)} files")
            return True
        except Exception as e:
            print(f"Error loading manifest: {e}")
            return False
    
    def verify_file(self, file_info: pd.Series) -> bool:
        year = int(file_info['year'])
        filename = file_info['filename']
        expected_bytes = int(file_info['bytes'])
        expected_sha256 = file_info['sha256']
        
        file_path = self.data_dir / str(year) / filename
        
        if not file_path.exists():
            return False
        
        actual_bytes = file_path.stat().st_size
        if actual_bytes != expected_bytes:
            return False
        
        try:
            sha256_hash = hashlib.sha256()
            with open(file_path, 'rb') as f:
                for byte_block in iter(lambda: f.read(4096), b""):
                    sha256_hash.update(byte_block)
            actual_sha256 = sha256_hash.hexdigest()
            
            if actual_sha256 != expected_sha256:
                return False
        except Exception:
            return False
        
        return True
    
    def verify_all_files(self) -> List[Path]:
        if self.manifest is None:
            if not self.load_manifest():
                return []
        
        verified = []
        for _, file_info in self.manifest.iterrows():
            if self.verify_file(file_info):
                year = int(file_info['year'])
                filename = file_info['filename']
                verified.append(self.data_dir / str(year) / filename)
        
        print(f"Verified {len(verified)} files")
        return verified
    
    def load_tick_data(self, file_paths: List[Path]) -> pd.DataFrame:
        print("Loading tick data...")
        all_ticks = []
        
        for i, file_path in enumerate(file_paths):
            try:
                df = pd.read_csv(file_path, compression='gzip')
                
                if 'DateTime' not in df.columns or 'Price' not in df.columns:
                    continue
                
                df['timestamp'] = pd.to_datetime(df['DateTime'], utc=True)
                if not df['timestamp'].is_monotonic_increasing:
                    df = df.sort_values('timestamp').reset_index(drop=True)
                
                df['price'] = df['Price'].astype(float)
                df['volume'] = df['Volume'].astype(float) if 'Volume' in df.columns else 1.0
                df['contract'] = file_path.stem.split('_')[0]
                df['source_file'] = file_path.name
                
                if (df['price'] <= 0).any():
                    continue
                
                df_subset = df[['timestamp', 'price', 'volume', 'contract', 'source_file']].copy()
                all_ticks.append(df_subset)
                
                if (i + 1) % 50 == 0:
                    print(f"  Loaded {i + 1}/{len(file_paths)} files...")
                    
            except Exception as e:
                continue
        
        if not all_ticks:
            return pd.DataFrame()
        
        ticks = pd.concat(all_ticks, ignore_index=True)
        ticks = ticks.sort_values('timestamp').reset_index(drop=True)
        
        print(f"Loaded {len(ticks):,} total ticks")
        return ticks


class FeatureExtractor:
    """Extracts causal features from tick data."""
    
    def __init__(self, ticks: pd.DataFrame):
        self.ticks = ticks
        self.minute_features = None
        self.precompute_minute_features()
    
    def precompute_minute_features(self):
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
                
                'total_volume': np.sum(volumes),
                'avg_volume': np.mean(volumes),
                'volume_volatility': np.std(volumes) if len(volumes) > 0 else 0,
                'volume_momentum': np.mean(volumes) if len(volumes) > 0 else 0,
                
                'price_change_pct': (prices[-1] - prices[0]) / prices[0] * 100 if prices[0] > 0 else 0,
                'max_price_change': np.max(np.abs(price_changes)) if len(price_changes) > 0 else 0,
                'min_price_change': np.min(np.abs(price_changes)) if len(price_changes) > 0 else 0,
                'avg_price_change': np.mean(np.abs(price_changes)) if len(price_changes) > 0 else 0,
                'price_change_consistency': np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
                'price_change_direction': np.sum(np.sign(price_changes)) if len(price_changes) > 0 else 0,
                
                'high_low_ratio': np.max(prices) / (np.min(prices) + 1e-10) if len(prices) > 0 else 0,
                'close_position': (prices[-1] - np.min(prices)) / (np.max(prices) - np.min(prices) + 1e-10) if len(prices) > 0 else 0,
                
                'momentum_1': prices[-1] - prices[-2] if len(prices) > 1 else 0,
                'momentum_5': prices[-1] - prices[-6] if len(prices) > 5 else 0,
                'momentum_10': prices[-1] - prices[-11] if len(prices) > 10 else 0,
                'momentum_20': prices[-1] - prices[-21] if len(prices) > 20 else 0,
                
                'price_acceleration': np.mean(price_changes[1:] - price_changes[:-1]) if len(price_changes) > 1 else 0,
                'price_jitter': np.std(price_changes[1:] - price_changes[:-1]) if len(price_changes) > 1 else 0,
                'price_skewness': np.mean((price_changes - np.mean(price_changes))**3) / (np.std(price_changes)**3 + 1e-10) if len(price_changes) > 0 else 0,
                'price_kurtosis': np.mean((price_changes - np.mean(price_changes))**4) / (np.std(price_changes)**4 + 1e-10) if len(price_changes) > 0 else 0,
                'price_skewness_robust': np.median((price_changes - np.median(price_changes))**3) / (np.median(np.abs(price_changes - np.median(price_changes)))**3 + 1e-10) if len(price_changes) > 0 else 0,
                'price_kurtosis_robust': np.median((price_changes - np.median(price_changes))**4) / (np.median(np.abs(price_changes - np.median(price_changes)))**4 + 1e-10) if len(price_changes) > 0 else 0,
                
                'tick_rate_variability': np.std(np.diff(timestamps)) if len(timestamps) > 1 else 0,
                'price_impact_ratio': np.abs(np.mean(price_changes)) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
                'liquidity_proxy': len(group) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
                
                'trend_strength': abs(np.mean(price_changes)) / (np.std(price_changes) + 1e-10) if len(price_changes) > 0 else 0,
                'trend_consistency': np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
                'trend_reversal': np.mean(np.sign(price_changes[1:]) != np.sign(price_changes[:-1])) if len(price_changes) > 1 else 0,
                
                'price_persistence': np.mean(np.sign(price_changes[1:]) == np.sign(price_changes[:-1])) if len(price_changes) > 1 else 0,
                'price_mean_reversion': np.mean(np.abs(price_changes) / (np.abs(prices[-1] - prices[0]) + 1e-10)) if len(price_changes) > 0 else 0,
                'price_volatility_regime': np.std(price_changes[-10:]) if len(price_changes) >= 10 else 0,
                'price_trend_regime': np.mean(price_changes[-10:]) if len(price_changes) >= 10 else 0,
                'tick_cluster_intensity': np.max(np.diff(timestamps)) if len(timestamps) > 1 else 0,
                'price_gaps': np.sum(np.abs(price_changes) > np.std(price_changes) * 2) if len(price_changes) > 0 else 0,
                'price_continuity': np.mean(np.abs(price_changes) < np.std(price_changes)) if len(price_changes) > 0 else 0,
                
                'price_velocity': (prices[-1] - prices[0]) / ((timestamps[-1] - timestamps[0]) / 1000 + 1e-10) if len(prices) > 1 else 0,
                'price_acceleration_2': np.mean(price_changes[2:] - price_changes[:-2]) if len(price_changes) > 2 else 0,
                'price_volatility_trend': np.std(price_changes[-5:]) - np.std(price_changes[:5]) if len(price_changes) >= 10 else 0,
                'tick_rate_trend': len(group) / ((timestamps[-1] - timestamps[0]) / 1000 + 1e-10) if len(group) > 1 else 0,
                
                # Order flow features
                'buy_pressure': np.sum(volumes[1:][price_changes > 0]) / (np.sum(volumes) + 1e-10) if len(price_changes) > 0 else 0,
                'sell_pressure': np.sum(volumes[1:][price_changes < 0]) / (np.sum(volumes) + 1e-10) if len(price_changes) > 0 else 0,
                'volume_imbalance': np.sum(volumes[1:][price_changes > 0]) - np.sum(volumes[1:][price_changes < 0]) if len(price_changes) > 0 else 0,
                'price_volume_correlation': np.corrcoef(price_changes, volumes[1:]) [0,1] if len(price_changes) > 1 and len(volumes) > 1 else 0,
                
                # Advanced microstructure features
                'price_impact_per_tick': np.abs(price_changes[-1]) / (volumes[-1] + 1e-10) if len(price_changes) > 0 and len(volumes) > 0 else 0,
                'volume_weighted_price': np.sum(prices * volumes) / (np.sum(volumes) + 1e-10) if len(volumes) > 0 else 0,
                'price_volume_ratio': np.mean(np.abs(price_changes)) / (np.mean(volumes) + 1e-10) if len(price_changes) > 0 and len(volumes) > 0 else 0,
                'tick_size_consistency': np.std(np.abs(price_changes)) / (np.mean(np.abs(price_changes)) + 1e-10) if len(price_changes) > 0 else 0,
                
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
        decision_minute = decision_time.floor('min')
        
        relevant_minutes = self.minute_features[
            (self.minute_features['minute'] < decision_minute)
        ].tail(lookback_minutes)
        
        if len(relevant_minutes) == 0:
            return {}
        
        features = {}
        feature_cols = [col for col in relevant_minutes.columns if col != 'minute']
        
        for col in feature_cols:
            if col in ['hour_of_day', 'minute_of_day', 'day_of_week', 'is_market_open', 'is_morning', 'is_afternoon']:
                features[col] = relevant_minutes.iloc[-1][col]
            else:
                features[col] = relevant_minutes[col].mean()
        
        vn_time = decision_time.tz_convert(VN_TZ)
        features['decision_hour'] = vn_time.hour
        features['decision_minute'] = vn_time.minute
        features['decision_day_of_week'] = vn_time.dayofweek
        features['decision_is_market_open'] = 1 if 9 <= vn_time.hour < 15 else 0
        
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
        decision_time = decision.decision_time.to_datetime64()
        
        entry_idx = np.searchsorted(self.tick_timestamps, decision_time, side='right')
        if entry_idx >= len(self.tick_timestamps):
            return None
        
        entry_time = self.tick_timestamps[entry_idx]
        entry_price = self.tick_prices[entry_idx]
        entry_contract = self.tick_contracts[entry_idx]
        
        if entry_contract != decision.contract:
            return None
        
        entry_delay_ms = (entry_time - decision_time) / np.timedelta64(1, 'ms')
        
        target_exit_time = entry_time + np.timedelta64(TARGET_HORIZON_SECONDS, 's')
        exit_idx = np.searchsorted(self.tick_timestamps, target_exit_time, side='left')
        
        if exit_idx >= len(self.tick_timestamps):
            return None
        
        exit_time = self.tick_timestamps[exit_idx]
        exit_price = self.tick_prices[exit_idx]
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
        flat = frame["flat"].astype(bool)
        directional = frame.loc[~flat]
        total = int(len(directional))
        correct = int(directional["correct"].astype(bool).sum())
        
        conditional_da = (100.0 * correct / total) if total else None
        
        total_all = int(len(frame))
        correct_all = int(frame["correct"].astype(bool).sum())
        forced_da = (100.0 * correct_all / total_all) if total_all else None
        
        target_flat = int(flat.sum())
        prediction_flat = int((frame["prediction"] == 'FLAT').sum()) if "prediction" in frame.columns else 0
        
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


class ExperimentRunner:
    """Runs comprehensive experiments."""
    
    def __init__(self):
        self.data_loader = DataLoader(DATA_DIR, MANIFEST_PATH)
        self.feature_extractor = None
        self.decision_matcher = None
        self.experiments = []
        self.results = []
        
    def run(self):
        """Run comprehensive experiments."""
        print("=" * 80)
        print("COMPREHENSIVE 1-SECOND CONDITIONAL DA EXPERIMENT FRAMEWORK")
        print("=" * 80)
        
        start_time = time.time()
        
        # Step 1: Load and verify data
        print("\nStep 1: Loading and verifying data...")
        verified_files = self.data_loader.verify_all_files()
        if not verified_files:
            return
        
        ticks = self.data_loader.load_tick_data(verified_files)
        if len(ticks) == 0:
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
        
        # Step 7: Run experiments
        print("\nStep 7: Running experiments...")
        self.run_experiments(train_data, val_data, test_data)
        
        # Step 8: Generate comprehensive report
        print("\nStep 8: Generating comprehensive report...")
        self.generate_report(ticks)
        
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
        outcomes = []
        
        for i, decision in enumerate(decisions):
            outcome = self.decision_matcher.match_decision(decision)
            if outcome:
                outcome.decision_idx = i
                outcomes.append(outcome)
        
        return outcomes
    
    def build_feature_dataset(self, decisions: List[Decision], outcomes: List[Outcome]) -> pd.DataFrame:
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
    
    def run_experiments(self, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame):
        """Run comprehensive experiments."""
        # Define experiments to run
        experiments = [
            {
                'id': 'baseline_gradient_boosting',
                'name': 'Baseline Gradient Boosting',
                'model_type': 'gradient_boosting',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
            {
                'id': 'random_forest',
                'name': 'Random Forest',
                'model_type': 'random_forest',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
            {
                'id': 'extra_trees',
                'name': 'Extra Trees',
                'model_type': 'extra_trees',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
            {
                'id': 'hist_gradient_boosting',
                'name': 'Hist Gradient Boosting',
                'model_type': 'hist_gradient_boosting',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
            {
                'id': 'logistic_regression',
                'name': 'Logistic Regression',
                'model_type': 'logistic',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
            {
                'id': 'knn',
                'name': 'K-Nearest Neighbors',
                'model_type': 'knn',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
            {
                'id': 'ensemble',
                'name': 'Ensemble Method',
                'model_type': 'ensemble',
                'features': 'all',
                'threshold_range': np.arange(0.3, 0.8, 0.05),
                'confidence_range': np.arange(0.3, 0.9, 0.1)
            },
        ]
        
        for experiment in experiments:
            print(f"\nRunning experiment: {experiment['name']}")
            result = self.run_single_experiment(experiment, train_data, val_data, test_data)
            self.results.append(result)
            self.experiments.append(experiment)
    
    def run_single_experiment(self, experiment: Dict, train_data: pd.DataFrame, val_data: pd.DataFrame, test_data: pd.DataFrame) -> ExperimentResult:
        """Run a single experiment."""
        # Prepare features
        feature_cols = [col for col in train_data.columns if col not in [
            'decision_idx', 'decision_time', 'bar_time', 'open_price', 'close_price',
            'high_price', 'low_price', 'tick_count', 'contract',
            'entry_time', 'entry_price', 'exit_time', 'exit_price', 'outcome', 'flat',
            'price_change', 'holding_time_ms', 'entry_delay_ms', 'exit_delay_ms'
        ]]
        
        available_features = [col for col in feature_cols if col in train_data.columns]
        
        X_train = train_data[available_features].fillna(0)
        y_train = (train_data['outcome'] == 'UP').astype(int)
        
        X_val = val_data[available_features].fillna(0)
        y_val = (val_data['outcome'] == 'UP').astype(int)
        
        X_test = test_data[available_features].fillna(0)
        
        # Create model based on type
        model = self.create_model(experiment['model_type'])
        
        # Train model
        model.fit(X_train, y_train)
        
        # Predict on validation
        val_pred_proba = model.predict_proba(X_val)[:, 1]
        
        # Predict on test
        test_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Optimize threshold and confidence on validation
        best_threshold = 0.5
        best_confidence = 0.5
        best_da = 0
        best_coverage = 0
        
        for threshold in experiment['threshold_range']:
            for confidence in experiment['confidence_range']:
                # Apply threshold to validation predictions
                val_pred_filtered = (val_pred_proba >= threshold).astype(int)
                
                # Apply confidence filtering
                val_confidence_filtered = val_pred_proba >= confidence
                
                # Calculate metrics on validation
                val_data_temp = val_data.copy()
                val_data_temp['prediction'] = np.where(val_pred_filtered == 1, 'UP', 'DOWN')
                val_data_temp['prediction_confidence'] = val_pred_proba
                val_data_temp['correct'] = (val_data_temp['prediction'] == val_data_temp['outcome']).astype(int)
                
                # Apply confidence filter - mark low confidence as FLAT
                val_data_temp.loc[~val_confidence_filtered, 'prediction'] = 'FLAT'
                val_data_temp.loc[~val_confidence_filtered, 'correct'] = 0
                
                val_metrics = MetricsCalculator.calculate_metrics(val_data_temp)
                
                coverage = val_metrics['directional_outcomes'] / len(val_data_temp) * 100
                
                if (val_metrics['conditional_da_pct'] and 
                    val_metrics['conditional_da_pct'] > best_da and 
                    coverage >= MIN_COVERAGE_PCT):
                    best_da = val_metrics['conditional_da_pct']
                    best_threshold = threshold
                    best_confidence = confidence
                    best_coverage = coverage
        
        # Apply best threshold and confidence to test
        test_pred_filtered = (test_pred_proba >= best_threshold).astype(int)
        test_confidence_filtered = test_pred_proba >= best_confidence
        
        test_data_temp = test_data.copy()
        test_data_temp['prediction'] = np.where(test_pred_filtered == 1, 'UP', 'DOWN')
        test_data_temp['prediction_confidence'] = test_pred_proba
        test_data_temp['correct'] = (test_data_temp['prediction'] == test_data_temp['outcome']).astype(int)
        
        # Apply confidence filter - mark low confidence as FLAT
        test_data_temp.loc[~test_confidence_filtered, 'prediction'] = 'FLAT'
        test_data_temp.loc[~test_confidence_filtered, 'correct'] = 0
        
        test_metrics = MetricsCalculator.calculate_metrics(test_data_temp)
        holding_stats = MetricsCalculator.calculate_holding_time_stats(test_data_temp)
        
        # Get git commit
        try:
            import subprocess
            git_commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=Path(__file__).parent.parent).decode().strip()
        except:
            git_commit = 'unknown'
        
        # Create experiment result
        result = ExperimentResult(
            experiment_id=experiment['id'],
            approach=experiment['name'],
            features=available_features,
            model_config={'type': experiment['model_type']},
            threshold=best_threshold,
            confidence=best_confidence,
            conditional_da_pct=test_metrics['conditional_da_pct'] or 0,
            coverage_pct=test_metrics['coverage_pct'],
            correct=test_metrics['correct'],
            directional_outcomes=test_metrics['directional_outcomes'],
            total_matched=test_metrics['total_matched'],
            target_flat_count=test_metrics['target_flat_count'],
            prediction_flat_count=test_metrics['prediction_flat_count'],
            holding_time_mean_ms=holding_stats.get('mean_ms', 0),
            holding_time_median_ms=holding_stats.get('median_ms', 0),
            holding_time_max_ms=holding_stats.get('max_ms', 0),
            validation_da_pct=best_da,
            validation_coverage_pct=best_coverage,
            test_da_pct=test_metrics['conditional_da_pct'] or 0,
            test_coverage_pct=test_metrics['coverage_pct'],
            timestamp=datetime.now().isoformat(),
            git_commit=git_commit,
            notes=f"Model: {experiment['model_type']}, Features: {len(available_features)}"
        )
        
        return result
    
    def create_model(self, model_type: str):
        """Create model based on type."""
        if model_type == 'gradient_boosting':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', GradientBoostingClassifier(n_estimators=300, max_depth=10, learning_rate=0.03, random_state=42))
            ])
        elif model_type == 'random_forest':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', RandomForestClassifier(n_estimators=300, max_depth=20, random_state=42))
            ])
        elif model_type == 'extra_trees':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', ExtraTreesClassifier(n_estimators=300, max_depth=20, random_state=42))
            ])
        elif model_type == 'hist_gradient_boosting':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', HistGradientBoostingClassifier(max_iter=300, max_depth=10, learning_rate=0.03, random_state=42))
            ])
        elif model_type == 'logistic':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', LogisticRegression(max_iter=1000, random_state=42))
            ])
        elif model_type == 'knn':
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', KNeighborsClassifier(n_neighbors=15))
            ])
        elif model_type == 'ensemble':
            # Create ensemble of multiple models
            models = [
                ('gb', GradientBoostingClassifier(n_estimators=200, max_depth=8, random_state=42)),
                ('rf', RandomForestClassifier(n_estimators=200, max_depth=15, random_state=42)),
                ('et', ExtraTreesClassifier(n_estimators=200, max_depth=15, random_state=42)),
            ]
            return Pipeline([
                ('scaler', StandardScaler()),
                ('model', VotingClassifier(estimators=models, voting='soft'))
            ])
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def generate_report(self, ticks: pd.DataFrame):
        """Generate comprehensive report."""
        # Create experiment results dataframe
        results_df = pd.DataFrame([{
            'experiment_id': r.experiment_id,
            'approach': r.approach,
            'conditional_da_pct': r.conditional_da_pct,
            'coverage_pct': r.coverage_pct,
            'correct': r.correct,
            'directional_outcomes': r.directional_outcomes,
            'total_matched': r.total_matched,
            'target_flat_count': r.target_flat_count,
            'prediction_flat_count': r.prediction_flat_count,
            'best_threshold': r.threshold,
            'confidence_threshold': r.confidence,
            'num_features': len(r.features),
            'holding_time_mean_ms': r.holding_time_mean_ms,
            'holding_time_median_ms': r.holding_time_median_ms,
            'holding_time_max_ms': r.holding_time_max_ms,
            'validation_da_pct': r.validation_da_pct,
            'validation_coverage_pct': r.validation_coverage_pct,
            'test_da_pct': r.test_da_pct,
            'test_coverage_pct': r.test_coverage_pct,
            'timestamp': r.timestamp,
            'git_commit': r.git_commit,
            'notes': r.notes,
        } for r in self.results])
        
        # Save results
        EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
        results_df.to_csv(EXPERIMENT_DIR / "experiment_results.csv", index=False)
        
        # Save detailed ledger for best result
        if self.results:
            best_result = max(self.results, key=lambda x: x.conditional_da_pct)
            print(f"\nBest result: {best_result.approach}")
            print(f"  DA: {best_result.conditional_da_pct:.2f}%")
            print(f"  Coverage: {best_result.coverage_pct:.2f}%")
            print(f"  Correct: {best_result.correct}")
            print(f"  Directional outcomes: {best_result.directional_outcomes}")
        
        # Print summary
        print("\n" + "=" * 80)
        print("EXPERIMENT SUMMARY")
        print("=" * 80)
        print(results_df[['experiment_id', 'approach', 'conditional_da_pct', 'coverage_pct', 'correct', 'directional_outcomes']].to_string())
        
        print(f"\nResults saved to {EXPERIMENT_DIR}")


def main():
    runner = ExperimentRunner()
    runner.run()


if __name__ == "__main__":
    main()
