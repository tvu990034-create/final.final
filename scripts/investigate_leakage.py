#!/usr/bin/env python3
"""
Deep investigation of potential data leakage in the 99.40% DA result.
"""

import sys
import os
from pathlib import Path
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def check_feature_timing(ticks_df: pd.DataFrame, decision_time: pd.Timestamp):
    """Check if features use data after decision_time."""
    print(f"\nChecking feature timing for {decision_time}:")
    
    # Get window data
    window_start = decision_time - timedelta(seconds=30)
    window_end = decision_time
    
    window_ticks = ticks_df[
        (ticks_df['timestamp'] >= window_start) & 
        (ticks_df['timestamp'] <= window_end)
    ]
    
    print(f"  Window: {window_start} to {window_end}")
    print(f"  Ticks in window: {len(window_ticks)}")
    
    if len(window_ticks) > 0:
        print(f"  First tick: {window_ticks.iloc[0]['timestamp']}")
        print(f"  Last tick: {window_ticks.iloc[-1]['timestamp']}")
        print(f"  Last tick price: {window_ticks.iloc[-1]['price']}")
        
        # Check if any ticks are after decision_time
        future_ticks = window_ticks[window_ticks['timestamp'] > decision_time]
        print(f"  Future ticks in window: {len(future_ticks)}")
        
        if len(future_ticks) > 0:
            print("  WARNING: Future ticks found in feature window!")
            print(future_ticks[['timestamp', 'price']].head())


def check_label_timing(ticks_df: pd.DataFrame, decision_time: pd.Timestamp, horizon_seconds: int = 1):
    """Check label timing."""
    print(f"\nChecking label timing for {decision_time}:")
    
    # Get current price
    current_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(decision_time))
    if current_idx >= len(ticks_df):
        print("  No current price found")
        return
        
    current_price = ticks_df.iloc[current_idx]['price']
    current_time = ticks_df.iloc[current_idx]['timestamp']
    
    print(f"  Current price: {current_price} at {current_time}")
    
    # Get future price
    future_time = decision_time + timedelta(seconds=horizon_seconds)
    future_idx = np.searchsorted(ticks_df['timestamp'].values, np.datetime64(future_time))
    
    if future_idx >= len(ticks_df):
        print("  No future price found")
        return
        
    future_price = ticks_df.iloc[future_idx]['price']
    future_time_actual = ticks_df.iloc[future_idx]['timestamp']
    
    print(f"  Future price: {future_price} at {future_time_actual}")
    print(f"  Price change: {(future_price - current_price) / current_price:.6f}")


def main():
    """Main investigation function."""
    print("=" * 80)
    print("DEEP INVESTIGATION OF DATA LEAKAGE")
    print("=" * 80)
    
    # Load a small subset
    all_data = []
    manifest = pd.read_csv("external/data/data/MANIFEST.csv")
    files_2025 = manifest[manifest['year'] == 2025].head(5)
    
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
    
    if not all_data:
        print("No data loaded")
        return
        
    ticks_df = pd.concat(all_data, ignore_index=True)
    ticks_df = ticks_df.sort_values('timestamp').reset_index(drop=True)
    print(f"Loaded {len(ticks_df):,} ticks")
    
    # Check a few sample times
    test_times = [
        ticks_df['timestamp'].iloc[len(ticks_df)//4],
        ticks_df['timestamp'].iloc[len(ticks_df)//2],
        ticks_df['timestamp'].iloc[3*len(ticks_df)//4]
    ]
    
    for decision_time in test_times:
        check_feature_timing(ticks_df, decision_time)
        check_label_timing(ticks_df, decision_time)
        print("-" * 40)
    
    # Check for any systematic bias
    print("\n" + "=" * 80)
    print("CHECKING FOR SYSTEMATIC BIAS")
    print("=" * 80)
    
    # Check if prices are trending
    prices = ticks_df['price'].values
    returns = np.diff(prices) / prices[:-1]
    
    print(f"Price statistics:")
    print(f"  Min: {np.min(prices):.2f}")
    print(f"  Max: {np.max(prices):.2f}")
    print(f"  Mean: {np.mean(prices):.2f}")
    print(f"  Std: {np.std(prices):.2f}")
    
    print(f"\nReturn statistics:")
    print(f"  Mean return: {np.mean(returns):.6f}")
    print(f"  Std return: {np.std(returns):.6f}")
    print(f"  Positive returns: {np.sum(returns > 0)}")
    print(f"  Negative returns: {np.sum(returns < 0)}")
    print(f"  Zero returns: {np.sum(returns == 0)}")
    
    # Check for autocorrelation
    if len(returns) > 100:
        autocorr = np.corrcoef(returns[:-1], returns[1:])[0, 1]
        print(f"\nLag-1 autocorrelation: {autocorr:.4f}")
    
    print("\n" + "=" * 80)
    print("INVESTIGATION COMPLETE")
    print("=" * 80)


if __name__ == "__main__":
    main()
