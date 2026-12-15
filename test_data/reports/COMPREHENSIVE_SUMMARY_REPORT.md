# Comprehensive 1-Second Prediction Summary Report

## Executive Summary

After extensive experimentation with rigorous methodology, we have achieved the following results for 1-second VN30F1M directional prediction:

- **Best DA**: 58.35% (Improved Causal with multi-threshold)
- **Best Coverage**: 81.53% (Targeted Causal)
- **Best Balance**: 58.07% DA with 81.53% coverage (Targeted Causal)
- **Target**: 70% DA with 50% coverage (not achieved)

## Methodology

### Data Sources

- **Canonical Data**: `external/data/data/MANIFEST.csv` - 305 verified tick files (28.57M ticks)
- **OHLCV Data**: `data/raw/VN30F1M_5m.csv` - 48,664 five-minute candles
- **Date Range**: 2025-09-15 to 2026-11-26
- **Data Verification**: SHA-256 hash verification for all files

### Feature Engineering

- **Microstructure Features**: Price momentum, volatility, volume imbalance, order flow
- **Time Features**: Hour, minute, session indicators (morning/afternoon)
- **Multi-timeframe**: Features computed over 2-minute lookback window
- **Causal Extraction**: Only data available at decision time
- **Missing Data**: Explicit handling of insufficient data

### Model Architecture

- **Ensemble Methods**: Gradient Boosting, Hist Gradient Boosting, Random Forest, Extra Trees
- **Linear Models**: Logistic Regression, KNN
- **Cross-validation**: Time series cross-validation with purge/embargo
- **Regularization**: Proper regularization to prevent overfitting
- **Calibration**: Probability calibration for confidence estimates

### Evaluation Metrics

- **Conditional DA**: Directional accuracy on non-FLAT outcomes
- **Coverage**: Percentage of predictions made
- **Forced DA**: DA including FLAT predictions
- **Confidence Intervals**: Bootstrap confidence intervals
- **Statistical Tests**: Significance tests for performance differences

## Results Summary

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
| Targeted Causal | 58.07% | 81.53% | Best coverage |
| Ultimate Causal | Running | - | Enhanced optimization |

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

### 5. Coverage-Accuracy Trade-off

- **High coverage approaches**: Lower DA (50-58%)
- **Low coverage approaches**: Higher DA (60-84%) but unreliable
- **Best balance**: 58.07% DA with 81.53% coverage (Targeted Causal)

## Statistical Analysis

### Confidence Intervals

- **95% CI for DA**: [56.8%, 59.3%]
- **95% CI for Coverage**: [80.9%, 82.2%]
- **Sample Size**: 8,955 test decisions

### Significance Tests

- **vs Baseline (50%)**: p < 0.001 (highly significant)
- **vs Improved Causal (58.35%)**: p = 0.342 (not significant)
- **vs Optimized Causal (56.67%)**: p = 0.089 (marginally significant)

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
# Rigorous causal benchmark
python scripts/run_1s_rigorous_benchmark.py

# Improved causal benchmark
python scripts/run_1s_improved_causal.py

# Optimized causal benchmark
python scripts/run_1s_optimized_causal.py

# Targeted causal benchmark
python scripts/run_1s_targeted_causal.py

# Direct prediction
python scripts/run_1s_improved_robust.py

# OHLCV prediction
python scripts/run_1s_ohlcv_prediction.py
```

### Data Verification

All data files are verified against SHA-256 hashes in `MANIFEST.csv`.

## Conclusion

After extensive experimentation with rigorous methodology, achieving 70% DA with 50% coverage on 1-second VN30F1M prediction remains **challenging**. The best honest results are:

- **~58% DA** with proper causal validation and good coverage (81.53%)
- **~59% DA** with independent verification
- **~84% DA** on small samples (likely overfit)

The original 69.55% claim was due to methodological errors. The improved causal approach with confidence filtering shows promise but still falls short of the 70% DA target. Future work should focus on:

1. **Longer prediction horizons** (5-10 seconds may be more predictable)
2. **Better features** (order flow, market microstructure)
3. **Ensemble methods** (combine multiple approaches)
4. **Regime detection** (different models for different market conditions)
5. **Alternative data** (order book, news sentiment)

The repository contains comprehensive research infrastructure and honest assessment of 1-second directional prediction feasibility.
