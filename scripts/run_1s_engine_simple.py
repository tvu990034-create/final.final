#!/usr/bin/env python3
"""
Simple engine-based prediction with confidence filtering.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

try:
    from reverse.worst_predictor.supertrend_volume_engine import supertrend_volume_z3_signal
    ENGINE_AVAILABLE = True
except ImportError:
    ENGINE_AVAILABLE = False
    print("Engine not available")


def load_ohlcv_data():
    """Load OHLCV data."""
    df = pd.read_csv("data/raw/VN30F1M_5m.csv")
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp').reset_index(drop=True)
    print(f"Loaded {len(df)} OHLCV candles")
    return df


def get_engine_predictions(ohlcv_df: pd.DataFrame) -> pd.Series:
    """Get engine predictions."""
    if not ENGINE_AVAILABLE:
        print("Engine not available")
        return pd.Series()
        
    try:
        predictions = supertrend_volume_z3_signal(ohlcv_df)
        print(f"Got {len(predictions)} engine predictions")
        return predictions
    except Exception as e:
        print(f"Error getting engine predictions: {e}")
        return pd.Series()


def load_tick_data():
    """Load tick data for validation."""
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files = manifest[manifest['year'] == 2025].head(30)
    
    print(f"Loading {len(files)} tick files...")
    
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
        combined = pd.concat(all_data, ignore_index=True)
        combined = combined.sort_values('timestamp').reset_index(drop=True)
        print(f"Loaded {len(combined):,} ticks")
        return combined
    else:
        return pd.DataFrame()


def evaluate_engine_predictions(ohlcv_df: pd.DataFrame, ticks_df: pd.DataFrame, engine_predictions: pd.Series):
    """Evaluate engine predictions on 1-second outcomes."""
    print("Evaluating engine predictions...")
    
    results = []
    
    for idx, row in ohlcv_df.iterrows():
        decision_time = row['timestamp']
        engine_pred = engine_predictions.iloc[idx] if idx < len(engine_predictions) else 0
        
        if engine_pred == 0:
            continue
        
        # Get 1-second outcome
        current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(decision_time))
        future_time = decision_time + timedelta(seconds=1)
        future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
        
        if current_idx < len(ticks_df) and future_idx < len(ticks_df):
            current_price = ticks_df.iloc[current_idx]['price']
            future_price = ticks_df.iloc[future_idx]['price']
            price_change = (future_price - current_price) / current_price
            
            if abs(price_change) < 0.0001:
                actual_direction = 0
            elif price_change > 0:
                actual_direction = 1
            else:
                actual_direction = -1
            
            # Check if engine prediction was correct
            if actual_direction != 0:
                correct = 1 if engine_pred == actual_direction else 0
            else:
                correct = 0  # FLAT outcome
            
            results.append({
                'timestamp': decision_time,
                'engine_pred': engine_pred,
                'actual_direction': actual_direction,
                'correct': correct,
                'price_change': price_change
            })
    
    results_df = pd.DataFrame(results)
    
    # Calculate metrics
    directional_mask = results_df['actual_direction'] != 0
    directional_results = results_df[directional_mask]
    
    if len(directional_results) > 0:
        da = directional_results['correct'].mean()
        coverage = len(directional_results) / len(results_df) if len(results_df) > 0 else 0
        
        print(f"\nEngine Performance:")
        print(f"  Total predictions: {len(results_df)}")
        print(f"  Directional outcomes: {len(directional_results)}")
        print(f"  Correct: {directional_results['correct'].sum()}")
        print(f"  DA: {da:.2%}")
        print(f"  Coverage: {coverage:.2%}")
    
    return results_df


def main():
    """Main function."""
    print("=" * 80)
    print("SIMPLE ENGINE-BASED PREDICTION")
    print("=" * 80)
    
    # Load data
    ohlcv_df = load_ohlcv_data()
    ticks_df = load_tick_data()
    
    if ticks_df.empty:
        print("No tick data loaded")
        return
        
    # Get engine predictions
    engine_predictions = get_engine_predictions(ohlcv_df)
    
    if engine_predictions.empty:
        print("No engine predictions")
        return
        
    # Evaluate engine predictions
    results_df = evaluate_engine_predictions(ohlcv_df, ticks_df, engine_predictions)
    
    # Save results
    results_dir = Path("test_data/reports")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    results_df.to_csv(results_dir / "ENGINE_EVALUATION_1S.csv", index=False)
    print(f"\nResults saved to {results_dir}")


if __name__ == "__main__":
    main()
