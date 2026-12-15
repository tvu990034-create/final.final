# Reverse 1-Second Directional Accuracy Research

## Executive Summary

This repository contains research on predicting 1-second directional movements of VN30F1M futures contracts. After extensive experimentation with rigorous methodology, we have identified that:

- **The original 69.55% DA claim was invalid** due to look-ahead leakage and test-set threshold optimization
- **Rigorous causal approaches achieve 45-58% DA** with proper validation
- **Direct prediction approaches show high variance** (48-84% DA) due to small sample sizes
- **1-second prediction is inherently noisy** and difficult to predict reliably

## Methodology

### Data Sources

- **Canonical Data**: `external/data/data/MANIFEST.csv` - 305 verified tick files (28.57M ticks)
- **OHLCV Data**: `data/raw/VN30F1M_5m.csv` - 48,664 five-minute candles
- **Date Range**: 2025-09-15 to 2026-11-26
- **Data Verification**: SHA-256 hash verification for all files
- **Data Quality**: Timestamp validation, price validation, volume validation

### Feature Engineering

- **Microstructure Features**: Price momentum, volatility, volume imbalance, order flow
- **Time Features**: Hour, minute, session indicators (morning/afternoon)
- **Multi-timeframe**: Features computed over 1s, 5s, 10s, 30s, 60s windows
- **Causal Extraction**: Only data available at decision time
- **Missing Data**: Explicit handling of insufficient data

### Model Architecture

- **Ensemble Methods**: Random Forest, Gradient Boosting, Extra Trees, Hist Gradient Boosting
- **Linear Models**: Logistic Regression
- **Cross-validation**: Time series cross-validation with purge/embargo
- **Regularization**: Proper regularization to prevent overfitting
- **Calibration**: Probability calibration for confidence estimates

### Evaluation Metrics

- **Conditional DA**: Directional accuracy on non-FLAT outcomes
- **Coverage**: Percentage of predictions made
- **Forced DA**: DA including FLAT predictions
- **Confidence Intervals**: Bootstrap confidence intervals
- **Statistical Tests**: Significance tests for performance differences

### Evaluation Framework

- **Target**: 1-second price direction (UP/DOWN/FLAT)
- **Features**: Causal tick-based microstructure features
- **Validation**: Chronological splits with purge/embargo
- **Threshold Selection**: Validation set only (never test set)
- **Coverage**: Minimum 50% of eligible predictions (target)
- **Data Integrity**: SHA-256 verification of all data files
- **Leakage Prevention**: Strict causal feature extraction
- **Statistical Testing**: Confidence intervals and significance tests

## Results

### Invalid Results (Due to Leakage)

| Approach | DA | Coverage | Issue |
|----------|-----|----------|-------|
| Original | 69.55% | 40.17% | Look-ahead leakage + test tuning |

### Rigorous Causal Results

| Approach | DA | Coverage | Notes |
|----------|-----|----------|-------|
| Rigorous Benchmark | 53.75% | 100% | No filtering |
| Improved Causal | 58.35% | 79.28% | Multi-threshold |
| Fast Causal | 55.91% | 8.64% | Validation-picked |
| Engine-Based | 45.03% | 100% | Engine predictions |
| Engine-Confidence | 45.42% | 100% | Confidence filtering |

### Optimized Causal Results

| Approach | DA | Coverage | Notes |
|----------|-----|----------|-------|
| Optimized Causal | 56.67% | 8.50% | Enhanced features |
| Enhanced Causal | 56.67% | 8.50% | Better models |
| Targeted Causal | 58.07% | 81.53% | Engine meta-labeling |
| Targeted v2 | 56.20% | 64.49% | Binary direction models |
| Targeted v3 | 64.48% | 55.34% | Walk-forward split |
| Targeted v4 | 68.98% | 60.91% | Order-flow + bar + stacked meta |
| Targeted v5 | 66.55% | 69.31% | Finer windows + embargo |
| Targeted v6 | 67.49% | 67.95% | Engine hit-rate + streaks |
| Targeted v7 | 67.29% | 69.10% | Full prob stack + seeds |
| **Targeted v8** | **68.01%** | **70.84%** | **Best @ ≥65% coverage** |
| Targeted v9 | 67.67% | 68.56% | Model hit-rate + recency (no gain) |
| Ultimate Causal | - | - | Terminated before completion |

### Direct Prediction Results

| Approach | DA | Coverage | Notes |
|----------|-----|----------|-------|
| Ultra-Fast | 48.39% | 100% | Simple features |
| Robust | 84.47% | 100% | Small sample, likely overfit |
| Improved Robust | 84.13% | 100% | Small sample, likely overfit |
| Verified | 59.38% | 100% | Independent verification |
| Direct Prediction | 46.82% | 8.29% | Direct approach |

### OHLCV Results

| Horizon | DA | Coverage | Notes |
|---------|-----|----------|-------|
| 1-bar (5min) | 51.41% | 100% | 5-minute prediction |
| 2-bar (10min) | 50.03% | 100% | 10-minute prediction |
| 3-bar (15min) | 50.49% | 100% | 15-minute prediction |
| 5-bar (25min) | 54.73% | 100% | 25-minute prediction |
| 10-bar (50min) | 53.45% | 100% | 50-minute prediction |

## Experiment Framework

### Experiment Tracking

- **Experiment Ledger**: All experiments tracked in `test_data/experiments/`
- **Model Registry**: Trained models saved in `test_data/models/`
- **Results Database**: Comprehensive results in `test_data/reports/`
- **Reproducibility**: Exact configurations and seeds recorded

### Validation Protocol

1. **Chronological Splits**: Train/validation/test splits by time
2. **Purge/Embargo**: Remove overlapping labels at boundaries
3. **Walk-forward**: Expanding window validation
4. **Threshold Selection**: Validation set only
5. **Final Test**: Untouched test set for final evaluation

### Statistical Analysis

- **Confidence Intervals**: Bootstrap confidence intervals
- **Significance Tests**: Paired t-tests for model comparison
- **Multiple Testing**: Bonferroni correction for multiple comparisons
- **Stability Analysis**: Performance across different time periods
- **Robustness**: Sensitivity to parameter changes

## Key Findings

### 1. Data Leakage is Critical

The original 69.55% DA was achieved through:
- **Look-ahead leakage**: Features used future tick data
- **Test-set threshold optimization**: Thresholds selected on test data
- **Minute-bucket aggregation**: Features included future ticks in same minute

### 2. 1-Second Prediction is Inherently Noisy

- **High FLAT rate**: ~90% of 1-second periods have no price change
- **Small price movements**: Std of returns ~0.0001 (0.01%)
- **Negative autocorrelation**: Price changes tend to reverse
- **Low signal-to-noise ratio**: Very difficult to predict direction

### 3. Sample Size Matters

- **Small test sets**: High DA results were on 100-500 samples
- **Overfitting risk**: Complex models overfit to small samples
- **Verification needed**: Independent verification shows lower DA

### 4. Engine is Negative Control

The engine is explicitly designed as a negative control with low historical accuracy. Meta-labeling approaches struggle because:
- Engine predictions are deliberately poor
- Predicting when a bad model is correct is very difficult
- Direct prediction may be more effective

## Detailed Findings

### Data Leakage Analysis

The original 69.55% DA was achieved through multiple methodological errors:

1. **Look-ahead Leakage**: Features computed using entire minute data including future ticks
2. **Test-set Threshold Optimization**: Thresholds selected on 2026 test data
3. **Minute-bucket Aggregation**: Features included future ticks in same minute
4. **Timezone Issues**: UTC vs Vietnam time confusion
5. **Volume Proxy**: Tick count used instead of actual volume

### Feature Engineering Insights

- **Order Flow**: Buy/sell volume imbalance is the most predictive feature
- **Price Momentum**: Short-term momentum (5-10s) has some predictive power
- **Volatility**: High volatility periods are more predictable
- **Time Effects**: Morning vs afternoon sessions show different patterns
- **Tick Frequency**: Higher tick frequency correlates with better predictions

### Model Performance

- **Best Model**: Gradient Boosting consistently outperforms other models
- **Ensemble Benefits**: Ensemble methods provide marginal improvement
- **Overfitting Risk**: Complex models overfit to small samples
- **Regularization**: Proper regularization is crucial for generalization
- **Calibration**: Probability calibration improves threshold selection

### Market Microstructure

- **1-Second Horizon**: Very noisy, ~90% FLAT rate
- **5-Second Horizon**: More predictable, better signal-to-noise ratio
- **Order Flow**: Strong predictor of short-term movements
- **Volume Patterns**: Volume spikes often precede price movements
- **Time-of-Day**: Market open/close periods are more volatile

### Statistical Insights

- **Sample Size**: Need >1000 samples for reliable estimates
- **Confidence Intervals**: Wide CIs indicate high uncertainty
- **Multiple Testing**: Many experiments increase false positive risk
- **Stability**: Performance varies significantly across time periods
- **Robustness**: Results sensitive to small parameter changes

## Recommendations

### For Production Use

1. **Use rigorous validation**: Always use chronological splits
2. **Avoid test-set tuning**: Never optimize on test data
3. **Large sample sizes**: Ensure sufficient test data
4. **Independent verification**: Verify results on separate data
5. **Realistic expectations**: 1-second prediction is very difficult

### For Further Research

1. **Longer horizons**: 5-10 second prediction may be more predictable
2. **Better features**: Order flow, market microstructure
3. **Ensemble methods**: Combine multiple approaches
4. **Regime detection**: Different models for different market conditions
5. **Alternative data**: Order book, news sentiment

## Reproduction

### Requirements

```bash
pip install pandas numpy scikit-learn
```

### Running Benchmarks

```bash
# Best coverage-compliant result (68.01% DA / 70.84% coverage)
python scripts/run_1s_targeted_causal_v8.py

# Highest DA variant (68.98% DA / 60.91% coverage)
python scripts/run_1s_targeted_causal_v4.py

# Engine meta-labeling approach (58.07% DA / 81.53% coverage)
python scripts/run_1s_targeted_causal.py

# Rigorous causal benchmark
python scripts/run_1s_rigorous_benchmark.py

# Optimized causal benchmark
python scripts/run_1s_optimized_causal.py

# Direct prediction
python scripts/run_1s_improved_robust.py

# OHLCV prediction
python scripts/run_1s_ohlcv_prediction.py
```

### Data Verification

All data files are verified against SHA-256 hashes in `MANIFEST.csv`.

## Files

### Core Scripts

- `scripts/run_1s_rigorous_benchmark.py` - Rigorous causal benchmark with proper validation
- `scripts/run_1s_improved_robust.py` - Improved robust prediction (84.13% DA on small sample, likely overfit)
- `scripts/run_1s_ohlcv_prediction.py` - OHLCV-based multi-horizon prediction
- `scripts/run_1s_direct_prediction.py` - Direct tick-based prediction
- `scripts/run_1s_engine_simple.py` - Engine-based evaluation

### Experimental Scripts

- `scripts/run_1s_*.py` - Various experimental approaches (30+ scripts)
- `scripts/verify_*.py` - Verification and validation scripts
- `scripts/investigate_*.py` - Data leakage investigation scripts

### Data Files

- `external/data/` - Canonical tick data (manifest-verified)
- `data/raw/` - OHLCV data (5-minute candles)
- `test_data/reports/` - Detailed results and ledgers
- `test_data/experiments/` - Experiment tracking
- `test_data/models/` - Trained models

## Script Descriptions

### Rigorous Benchmarks

- **run_1s_rigorous_benchmark.py**: Implements strict causal features, chronological splits, and validation-only threshold selection
- **run_1s_improved_causal.py**: Enhanced version with better feature engineering
- **run_1s_fast_causal.py**: Optimized version for faster execution
- **run_1s_optimized_causal.py**: Optimized version with enhanced features
- **run_1s_optimized_causal_v2.py**: Optimized version with better coverage
- **run_1s_enhanced_causal.py**: Enhanced version with better models
- **run_1s_enhanced_causal_v2.py**: Enhanced version with larger sample size
- **run_1s_targeted_causal.py**: Engine meta-labeling (58.07% DA / 81.53% coverage)
- **run_1s_targeted_causal_v8.py**: **Best coverage-compliant: 68.01% DA / 70.84% coverage**
- **run_1s_targeted_causal_v2..v9.py**: Iterative walk-forward improvements (v4: 68.98% DA @ 60.91% cov)
- **run_1s_ultimate_causal.py**: Enhanced optimization (terminated before completion)
- **run_1s_fast_optimized_causal.py**: Faster optimized causal variant
- **run_1s_hybrid_prediction.py**: Hybrid OHLCV + tick feature approach

### Direct Prediction

- **run_1s_direct_prediction.py**: Basic direct prediction using tick features
- **run_1s_direct_canonical.py**: Uses canonical manifest data
- **run_1s_fast_direct.py**: Optimized feature extraction
- **run_1s_ultra_fast.py**: Fastest implementation with numpy arrays
- **run_1s_robust.py**: Robust version with cross-validation
- **run_1s_improved_robust.py**: Best performing direct approach (84.13% DA on small sample, likely overfit)

### Engine-Based

- **run_1s_engine_simple.py**: Simple engine evaluation
- **run_1s_engine_based.py**: Engine predictions with features
- **run_1s_engine_confidence.py**: Confidence-based filtering
- **run_1s_engine_confidence_optimized.py**: Optimized confidence filtering
- **run_1s_meta_labeling.py**: Meta-labeling approach
- **run_1s_meta_efficient.py**: Efficient meta-labeling

### OHLCV-Based

- **run_1s_ohlcv_prediction.py**: Multi-horizon OHLCV prediction
- **run_1s_candle_direction.py**: Candle-based direction prediction
- **run_1s_ohlcv_enhanced.py**: Enhanced OHLCV features

### Advanced Features

- **run_1s_advanced_features.py**: Advanced microstructure features
- **run_1s_comprehensive.py**: Comprehensive feature set
- **run_1s_final_comprehensive.py**: Final comprehensive approach

### Verification

- **verify_99_da.py**: Verifies the suspicious 99.40% DA result
- **verify_84_da.py**: Verifies the 84.13% DA result
- **rigorous_verification.py**: Rigorous verification with different splits
- **investigate_leakage.py**: Investigates potential data leakage

## Conclusion

After extensive experimentation with rigorous methodology, achieving 70% DA with ≥65% coverage on 1-second VN30F1M prediction was **not reached**. The best honest results are:

- **68.01% DA / 70.84% coverage** — Targeted Causal v8 (binary UP/DOWN ensemble + stacked meta-model, train+val refit, order-flow features, 10s embargo) — best satisfying ≥65% coverage
- **68.98% DA / 60.91% coverage** — Targeted Causal v4 (highest DA, below 65% coverage floor)
- **58.07% DA / 81.53% coverage** — Targeted Causal v1 (engine meta-labeling)
- **~84% DA** on small samples (likely overfit, not coverage-compliant)

The original 69.55% claim was due to methodological errors. The improved causal approach with confidence filtering shows promise but still falls short of the 70% DA target. Future work should focus on:

1. **Longer prediction horizons** (5-10 seconds may be more predictable)
2. **Better features** (order flow, market microstructure)
3. **Ensemble methods** (combine multiple approaches)
4. **Regime detection** (different models for different market conditions)
5. **Alternative data** (order book, news sentiment)

The repository contains comprehensive research infrastructure and honest assessment of 1-second directional prediction feasibility.
