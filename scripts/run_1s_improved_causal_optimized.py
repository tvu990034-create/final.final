"""
Improved 1-second Conditional DA with Causal Features - Optimized Version

Fixes critical bugs:
1. Look-ahead leakage: Uses only completed minutes before decision
2. Threshold selection: Uses validation set for optimization
3. Feature engineering: Vietnam timezone, volume proxy, duplicates
4. Presentation: Separates FLAT types
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
from typing import Dict, Tuple, List
import warnings
import sys
import time

warnings.filterwarnings('ignore')

# Constants
TICK_DATA_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\external\data\data")
REPORTS_DIR = Path(r"C:\Users\HAI VU\Downloads\reverse-1-second\test_data\reports")

# Set pandas to be more efficient
pd.set_option('mode.chained_assignment', None)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)


def load_tick_data_fast():
    """Load tick data efficiently."""
    print("Loading tick data...")
    all_ticks = []
    
    # Find all tick files in 2025 and 2026 directories
    tick_files = []
    for year in ['2025', '2026']:
        year_dir = TICK_DATA_DIR / year
        if year_dir.exists():
            # Find files matching VN30F*_YYYYMMDD.csv.gz pattern
            tick_files.extend(list(year_dir.glob("VN30F*_*.csv.gz")))
    
    print(f"Found {len(tick_files)} tick files")
    
    for i, tick_file in enumerate(tick_files):
        try:
            # Read compressed CSV
            df = pd.read_csv(tick_file, compression='gzip')
            
            # Handle different column names
            time_col = None
            for col in ['DateTime', 'time', 'timestamp', 'datetime', 'date']:
                if col in df.columns:
                    time_col = col
                    break
            
            if time_col is None:
                continue
            
            # Convert timestamp
            df['timestamp'] = pd.to_datetime(df[time_col], utc=True)
            df = df.sort_values('timestamp').reset_index(drop=True)
            
            # Get price column
            price_col = None
            for col in ['Price', 'price', 'close', 'last_price']:
                if col in df.columns:
                    price_col = col
                    break
            
            if price_col is None:
                continue
            
            # Get volume column
            volume_col = None
            for col in ['Volume', 'volume', 'qty', 'quantity']:
                if col in df.columns:
                    volume_col = col
                    break
            
            # Select columns
            cols = ['timestamp', price_col]
            if volume_col:
                cols.append(volume_col)
            
            df_subset = df[cols].copy()
            df_subset.columns = ['timestamp', 'price', 'volume'] if volume_col else ['timestamp', 'price']
            
            all_ticks.append(df_subset)
            
            if (i + 1) % 50 == 0:
                print(f"  Loaded {i + 1}/{len(tick_files)} files...")
                
        except Exception as e:
            print(f"  Error loading {tick_file}: {e}")
            continue
    
    if not all_ticks:
        print("No tick data loaded!")
        return pd.DataFrame()
    
    # Concatenate all ticks
    ticks = pd.concat(all_ticks, ignore_index=True)
    ticks = ticks.sort_values('timestamp').reset_index(drop=True)
    
    print(f"Loaded {len(ticks):,} total ticks")
    return ticks


def precompute_minute_features(ticks: pd.DataFrame) -> pd.DataFrame:
    """
    Pre-compute minute-level features from tick data.
    This is much faster than computing features per decision.
    """
    print("Pre-computing minute-level features...")
    
    # Convert timestamp to nanoseconds for efficient operations
    ticks['timestamp_ns'] = ticks['timestamp'].astype(np.int64)
    
    # Create minute buckets (floor to minute)
    ticks['minute'] = ticks['timestamp'].dt.floor('min')
    
    # Group by minute and compute features
    minute_features = []
    
    for minute, group in ticks.groupby('minute'):
        if len(group) < 2:
            continue
        
        prices = group['price'].values
        timestamps = group['timestamp_ns'].values
        
        price_changes = np.diff(prices)
        price_returns = np.diff(np.log(prices))
        
        # Basic features
        features = {
            'minute': minute,
            'tick_count_feat': len(group),
            'price_volatility': np.std(price_changes) if len(price_changes) > 0 else 0,
            'price_momentum': np.mean(price_changes) if len(price_changes) > 0 else 0,
            'price_range': np.max(prices) - np.min(prices) if len(prices) > 0 else 0,
            'price_trend': prices[-1] - prices[0] if len(prices) > 1 else 0,
            'avg_tick_interval': np.mean(np.diff(timestamps)) / 1e6 if len(timestamps) > 1 else 0,
            'tick_intensity': len(group) / 60.0,  # ticks per second in minute
            'price_up_ticks': np.sum(price_changes > 0) if len(price_changes) > 0 else 0,
            'price_down_ticks': np.sum(price_changes < 0) if len(price_changes) > 0 else 0,
            'price_flat_ticks': np.sum(price_changes == 0) if len(price_changes) > 0 else 0,
            'price_return_volatility': np.std(price_returns) if len(price_returns) > 0 else 0,
            'price_return_momentum': np.mean(price_returns) if len(price_returns) > 0 else 0,
            
            # Enhanced features
            'price_change_pct': (prices[-1] - prices[0]) / prices[0] * 100 if prices[0] > 0 else 0,
            'max_price_change': np.max(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            'min_price_change': np.min(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            'avg_price_change': np.mean(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            'price_change_consistency': np.mean(np.sign(price_changes)) if len(price_changes) > 0 else 0,
            'price_change_direction': np.sum(np.sign(price_changes)) if len(price_changes) > 0 else 0,
            
            # Volume features (using tick count as proxy)
            'tick_count_proxy': len(group),
            'volume_volatility': np.std(np.abs(price_changes)) if len(price_changes) > 0 else 0,
            'tick_rate': len(group) / ((timestamps[-1] - timestamps[0]) / 1e6 + 1e-10) if len(group) > 1 else 0,
            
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
            'tick_rate_variability': np.std(np.diff(timestamps)) / 1e6 if len(timestamps) > 1 else 0,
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
            'tick_cluster_intensity': np.max(np.diff(timestamps)) / 1e6 if len(timestamps) > 1 else 0,
            'price_gaps': np.sum(np.abs(price_changes) > np.std(price_changes) * 2) if len(price_changes) > 0 else 0,
            'price_continuity': np.mean(np.abs(price_changes) < np.std(price_changes)) if len(price_changes) > 0 else 0,
            
            # New features
            'price_velocity': (prices[-1] - prices[0]) / ((timestamps[-1] - timestamps[0]) / 1e6 + 1e-10) if len(prices) > 1 else 0,
            'price_acceleration_2': np.mean(price_changes[2:] - price_changes[:-2]) if len(price_changes) > 2 else 0,
            'price_volatility_trend': np.std(price_changes[-5:]) - np.std(price_changes[:5]) if len(price_changes) >= 10 else 0,
            'tick_rate_trend': len(group) / ((timestamps[-1] - timestamps[0]) / 1e6 + 1e-10) if len(group) > 1 else 0,
            
            # Time features - Vietnam timezone
            'hour_of_day': minute.tz_convert('Asia/Ho_Chi_Minh').hour,
            'minute_of_day': minute.tz_convert('Asia/Ho_Chi_Minh').hour * 60 + minute.tz_convert('Asia/Ho_Chi_Minh').minute,
            'day_of_week': minute.tz_convert('Asia/Ho_Chi_Minh').dayofweek,
            'is_market_open': 1 if 9 <= minute.tz_convert('Asia/Ho_Chi_Minh').hour < 15 else 0,
            'is_morning': 1 if 9 <= minute.tz_convert('Asia/Ho_Chi_Minh').hour < 12 else 0,
            'is_afternoon': 1 if 13 <= minute.tz_convert('Asia/Ho_Chi_Minh').hour < 15 else 0,
        }
        
        minute_features.append(features)
    
    minute_df = pd.DataFrame(minute_features)
    minute_df = minute_df.sort_values('minute').reset_index(drop=True)
    
    print(f"Pre-computed {len(minute_df):,} minute-level features")
    return minute_df


def get_features_for_decision_causal(decision_time: pd.Timestamp, minute_features: pd.DataFrame, lookback_minutes: int = 2) -> Dict[str, float]:
    """
    Get features for a decision using only completed minutes BEFORE the decision time.
    This ensures no look-ahead bias.
    """
    # Convert decision time to minute (floor)
    decision_minute = decision_time.floor('min')
    
    # Get minutes strictly before decision minute
    # A minute is "complete" only after it ends, so we need minutes < decision_minute
    relevant_minutes = minute_features[
        (minute_features['minute'] < decision_minute)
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
    vn_time = decision_time.tz_convert('Asia/Ho_Chi_Minh')
    features['decision_hour'] = vn_time.hour
    features['decision_minute'] = vn_time.minute
    features['decision_day_of_week'] = vn_time.dayofweek
    features['decision_is_market_open'] = 1 if 9 <= vn_time.hour < 15 else 0
    
    return features


def match_ticks_to_decisions(ticks: pd.DataFrame, decisions: pd.DataFrame, max_exit_delay_ms: int = 1000) -> pd.DataFrame:
    """Match decisions to tick outcomes (next-observed-trade-after-1-second)."""
    print("Matching decisions to tick outcomes...")
    
    # Sort ticks by timestamp
    ticks = ticks.sort_values('timestamp').reset_index(drop=True)
    tick_timestamps = ticks['timestamp'].values.astype('datetime64[ns]')
    tick_prices = ticks['price'].values
    
    results = []
    
    for idx, decision in decisions.iterrows():
        decision_time = pd.Timestamp(decision['decision_time']).to_datetime64()
        
        # Find entry: first tick at or after decision time
        entry_idx = np.searchsorted(tick_timestamps, decision_time)
        if entry_idx >= len(tick_timestamps):
            continue
        
        entry_time = tick_timestamps[entry_idx]
        entry_price = tick_prices[entry_idx]
        
        # Find exit: first tick at or after entry_time + 1 second
        target_exit_time = entry_time + np.timedelta64(1, 's')
        exit_idx = np.searchsorted(tick_timestamps, target_exit_time)
        
        # Allow exit to be delayed up to max_exit_delay_ms
        if exit_idx >= len(tick_timestamps):
            continue
        
        exit_time = tick_timestamps[exit_idx]
        exit_price = tick_prices[exit_idx]
        
        # Check if exit is too delayed
        exit_delay_ms = (exit_time - target_exit_time) / np.timedelta64(1, 'ms')
        if exit_delay_ms > max_exit_delay_ms:
            continue
        
        # Calculate outcome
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
        
        # Calculate holding time
        holding_time_ms = (exit_time - entry_time) / np.timedelta64(1, 'ms')
        
        results.append({
            'decision_idx': idx,
            'entry_time': entry_time,
            'entry_price': entry_price,
            'exit_time': exit_time,
            'exit_price': exit_price,
            'outcome': outcome,
            'flat': flat,
            'price_change': price_change,
            'holding_time_ms': holding_time_ms,
            'exit_delay_ms': exit_delay_ms,
        })
    
    outcomes_df = pd.DataFrame(results)
    print(f"Matched {len(outcomes_df)} decisions to tick outcomes")
    return outcomes_df


def build_simple_ledger(ticks: pd.DataFrame) -> pd.DataFrame:
    """Build a simple ledger of 5-minute decisions from tick data."""
    print("Building simple ledger...")
    
    # Create 5-minute bars from tick data
    ticks['bar_time'] = ticks['timestamp'].dt.floor('5min')
    
    # Aggregate to 5-minute bars
    bars = ticks.groupby('bar_time').agg({
        'price': ['first', 'last', 'max', 'min'],
        'timestamp': 'count'
    }).reset_index()
    
    bars.columns = ['bar_time', 'open', 'close', 'high', 'low', 'tick_count']
    bars = bars.sort_values('bar_time').reset_index(drop=True)
    
    # Create decisions at 5-minute intervals
    decisions = []
    for i in range(len(bars) - 1):
        decision_time = bars.iloc[i]['bar_time'] + pd.Timedelta(minutes=5)
        decisions.append({
            'decision_time': decision_time,
            'bar_time': bars.iloc[i]['bar_time'],
            'open': bars.iloc[i]['open'],
            'close': bars.iloc[i]['close'],
            'high': bars.iloc[i]['high'],
            'low': bars.iloc[i]['low'],
            'tick_count': bars.iloc[i]['tick_count'],
        })
    
    ledger = pd.DataFrame(decisions)
    print(f"Built ledger with {len(ledger)} decisions")
    return ledger


def build_feature_dataset(ledger: pd.DataFrame, outcomes: pd.DataFrame, minute_features: pd.DataFrame) -> pd.DataFrame:
    """Build feature dataset for ML training."""
    print("Building feature dataset...")
    
    # Merge ledger with outcomes
    merged = ledger.merge(outcomes, left_index=True, right_on='decision_idx', how='inner')
    
    # Add features for each decision
    features_list = []
    
    for idx, row in merged.iterrows():
        decision_time = row['decision_time']
        features = get_features_for_decision_causal(decision_time, minute_features, lookback_minutes=2)
        features_list.append(features)
    
    features_df = pd.DataFrame(features_list)
    features_df.index = merged.index
    
    # Combine with merged data
    result = pd.concat([merged, features_df], axis=1)
    
    print(f"Built feature dataset with {len(result)} rows and {len(features_df.columns)} features")
    return result


def calculate_metrics(frame: pd.DataFrame) -> dict:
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
    prediction_flat = int((frame["prediction_confidence"] < 0.3).sum()) if "prediction_confidence" in frame.columns else 0
    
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
    }


def main():
    """Main execution function."""
    print("=" * 80)
    print("IMPROVED 1-SECOND CONDITIONAL DA - CAUSAL FEATURES (OPTIMIZED)")
    print("=" * 80)
    
    start_time = time.time()
    
    # Step 1: Load tick data
    ticks = load_tick_data_fast()
    
    # Step 2: Pre-compute minute features (causal - no look-ahead)
    minute_features = precompute_minute_features(ticks)
    
    # Step 3: Build simple ledger
    ledger = build_simple_ledger(ticks)
    
    # Step 4: Match decisions to outcomes
    outcomes = match_ticks_to_decisions(ticks, ledger)
    
    # Step 5: Build feature dataset
    feature_dataset = build_feature_dataset(ledger, outcomes, minute_features)
    
    # Step 6: Split data by year for train/validation/test
    feature_dataset['year'] = pd.to_datetime(feature_dataset['decision_time']).dt.year
    
    train_data = feature_dataset[feature_dataset['year'] == 2025].copy()
    test_data = feature_dataset[feature_dataset['year'] == 2026].copy()
    
    # Further split train into train and validation
    train_data = train_data.sort_values('decision_time')
    split_idx = int(len(train_data) * 0.8)
    train_subset = train_data.iloc[:split_idx].copy()
    val_data = train_data.iloc[split_idx:].copy()
    
    print(f"\nData split:")
    print(f"  Train: {len(train_subset)} rows")
    print(f"  Validation: {len(val_data)} rows")
    print(f"  Test: {len(test_data)} rows")
    
    # Step 7: Prepare features and target
    feature_cols = [
        'tick_count_feat', 'price_volatility', 'price_momentum', 'price_range', 'price_trend',
        'avg_tick_interval', 'tick_intensity', 'price_up_ticks', 'price_down_ticks', 'price_flat_ticks',
        'price_return_volatility', 'price_return_momentum', 'price_change_pct', 'max_price_change',
        'min_price_change', 'avg_price_change', 'price_change_consistency', 'price_change_direction',
        'tick_count_proxy', 'volume_volatility', 'tick_rate', 'high_low_ratio', 'close_position',
        'momentum_1', 'momentum_5', 'momentum_10', 'momentum_20', 'price_acceleration', 'price_jitter',
        'price_skewness', 'price_kurtosis', 'price_skewness_robust', 'price_kurtosis_robust',
        'tick_rate_variability', 'price_impact_ratio', 'liquidity_proxy', 'trend_strength',
        'trend_consistency', 'trend_reversal', 'price_persistence', 'price_mean_reversion',
        'price_volatility_regime', 'price_trend_regime', 'tick_cluster_intensity', 'price_gaps',
        'price_continuity', 'price_velocity', 'price_acceleration_2', 'price_volatility_trend',
        'tick_rate_trend', 'hour_of_day', 'minute_of_day', 'day_of_week', 'is_market_open',
        'is_morning', 'is_afternoon', 'decision_hour', 'decision_minute', 'decision_day_of_week',
        'decision_is_market_open'
    ]
    
    # Filter to available features
    available_features = [col for col in feature_cols if col in train_subset.columns]
    print(f"\nUsing {len(available_features)} features")
    
    # Prepare training data
    X_train = train_subset[available_features].fillna(0)
    y_train = (train_subset['outcome'] == 'UP').astype(int)
    
    X_val = val_data[available_features].fillna(0)
    y_val = (val_data['outcome'] == 'UP').astype(int)
    
    X_test = test_data[available_features].fillna(0)
    y_test = (test_data['outcome'] == 'UP').astype(int)
    
    # Step 8: Train models
    print("\nTraining models...")
    
    models = {
        'gradient_boosting': Pipeline([
            ('scaler', StandardScaler()),
            ('model', GradientBoostingClassifier(n_estimators=100, max_depth=5, random_state=42))
        ]),
        'random_forest': Pipeline([
            ('scaler', StandardScaler()),
            ('model', RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42))
        ]),
        'extra_trees': Pipeline([
            ('scaler', StandardScaler()),
            ('model', ExtraTreesClassifier(n_estimators=100, max_depth=10, random_state=42))
        ]),
        'logistic': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(max_iter=1000, random_state=42))
        ]),
        'knn': Pipeline([
            ('scaler', StandardScaler()),
            ('model', KNeighborsClassifier(n_neighbors=5))
        ])
    }
    
    # Train and evaluate on validation set
    val_predictions = {}
    val_accuracies = {}
    
    for name, model in models.items():
        print(f"  Training {name}...")
        model.fit(X_train, y_train)
        
        # Predict on validation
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
    
    # Step 9: Optimize thresholds on validation set
    print("\nOptimizing thresholds on validation set...")
    
    best_threshold = 0.5
    best_da = 0
    best_coverage = 0
    
    for threshold in np.arange(0.3, 0.8, 0.05):
        # Apply threshold to validation predictions
        val_pred_filtered = (val_ensemble_proba >= threshold).astype(int)
        
        # Calculate metrics on validation
        val_metrics = calculate_metrics(val_data.assign(
            prediction=(val_pred_filtered == 1).map({True: 'UP', False: 'DOWN'}),
            prediction_confidence=val_ensemble_proba
        ))
        
        if val_metrics['conditional_da_pct'] and val_metrics['conditional_da_pct'] > best_da:
            best_da = val_metrics['conditional_da_pct']
            best_threshold = threshold
            best_coverage = val_metrics['directional_outcomes'] / len(val_data) * 100
    
    print(f"Best threshold: {best_threshold:.3f}")
    print(f"Validation DA: {best_da:.2f}%")
    print(f"Validation coverage: {best_coverage:.2f}%")
    
    # Step 10: Test on test set with optimal threshold
    print("\nTesting on test set...")
    
    test_predictions = {}
    test_accuracies = {}
    
    for name, model in models.items():
        test_pred_proba = model.predict_proba(X_test)[:, 1]
        test_pred = (test_pred_proba >= best_threshold).astype(int)
        test_accuracy = accuracy_score(y_test, test_pred)
        
        test_predictions[name] = test_pred_proba
        test_accuracies[name] = test_accuracy
        
        print(f"  {name}: {test_accuracy:.4f}")
    
    # Ensemble predictions
    test_ensemble_proba = np.mean(list(test_predictions.values()), axis=0)
    test_ensemble_pred = (test_ensemble_proba >= best_threshold).astype(int)
    test_ensemble_accuracy = accuracy_score(y_test, test_ensemble_pred)
    
    print(f"\nEnsemble test accuracy: {test_ensemble_accuracy:.4f}")
    
    # Step 11: Calculate final metrics
    test_data['prediction'] = np.where(test_ensemble_proba >= best_threshold, 'UP', 'DOWN')
    test_data['prediction_confidence'] = test_ensemble_proba
    test_data['correct'] = (test_data['prediction'] == test_data['outcome']).astype(int)
    
    test_metrics = calculate_metrics(test_data)
    
    print("\n" + "=" * 80)
    print("FINAL RESULTS (CAUSAL FEATURES)")
    print("=" * 80)
    print(f"Conditional DA: {test_metrics['conditional_da_pct']:.2f}%")
    print(f"Coverage: {test_metrics['directional_outcomes'] / test_metrics['total_matched'] * 100:.2f}%")
    print(f"Correct: {test_metrics['correct']}")
    print(f"Directional outcomes: {test_metrics['directional_outcomes']}")
    print(f"Target FLAT: {test_metrics['target_flat_count']}")
    print(f"Prediction FLAT: {test_metrics['prediction_flat_count']}")
    
    # Save results
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Save detailed results
    test_data.to_csv(REPORTS_DIR / "ONE_SECOND_IMPROVED_CAUSAL_OPTIMIZED_ledger.csv", index=False)
    
    # Save summary
    summary = pd.DataFrame([{
        'approach': 'improved_causal_optimized',
        'conditional_da_pct': test_metrics['conditional_da_pct'],
        'coverage_pct': test_metrics['directional_outcomes'] / test_metrics['total_matched'] * 100,
        'correct': test_metrics['correct'],
        'directional_outcomes': test_metrics['directional_outcomes'],
        'total_matched': test_metrics['total_matched'],
        'target_flat_count': test_metrics['target_flat_count'],
        'prediction_flat_count': test_metrics['prediction_flat_count'],
        'best_threshold': best_threshold,
        'validation_da': best_da,
        'validation_coverage': best_coverage,
    }])
    
    summary.to_csv(REPORTS_DIR / "ONE_SECOND_IMPROVED_CAUSAL_OPTIMIZED_summary.csv", index=False)
    
    print(f"\nResults saved to {REPORTS_DIR}")
    print(f"\nTotal execution time: {time.time() - start_time:.2f} seconds")


if __name__ == "__main__":
    main()
