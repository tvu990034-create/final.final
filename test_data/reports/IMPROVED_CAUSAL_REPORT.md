# Improved Causal Report

## Overview

The Improved Causal approach enhances the rigorous benchmark with better feature engineering and multi-threshold optimization.

## Methodology

### Improvements Over Rigorous Benchmark
- **Enhanced Features**: Additional microstructure features
- **Multi-threshold**: Multiple confidence thresholds tested
- **Better Validation**: Improved validation protocol
- **Optimized Models**: Tuned hyperparameters

### Data Sources
- Same as Rigorous Benchmark
- **Canonical Data**: `external/data/data/MANIFEST.csv`
- **Date Range**: 2025-09-15 to 2026-11-26

### Feature Engineering
- **Enhanced Microstructure**: More sophisticated order flow features
- **Multi-timeframe**: Additional time windows
- **Cross-window**: Features combining different timeframes
- **Causal**: Strict causal extraction maintained

## Results

### Performance Metrics
- **Conditional DA**: 58.35%
- **Coverage**: 79.28%
- **Correct Predictions**: 3,679
- **Directional Outcomes**: 6,305
- **Target FLAT**: 1,501
- **Prediction FLAT**: 1,432

### Detailed Statistics
- **Train Samples**: 3,055
- **Validation Samples**: 5,013
- **Test Samples**: 4,863
- **Feature Count**: 85
- **Models**: 6 models with ensemble

### Threshold Analysis
- **Best Threshold**: 0.300
- **Validation DA**: 62.15%
- **Test DA**: 58.35%
- **Coverage**: 79.28%

## Key Findings

### Strengths
1. **Higher Accuracy**: 58.35% vs 53.75% for rigorous benchmark
2. **Better Coverage**: 79.28% coverage maintained
3. **Improved Features**: Better feature engineering
4. **Robust Validation**: Still methodologically sound

### Limitations
1. **Still Moderate**: 58.35% DA is still not sufficient
2. **Coverage Trade-off**: Lower coverage than 100%
3. **Complexity**: More complex than rigorous benchmark
4. **Overfitting Risk**: More parameters to tune

### Insights
- **Threshold Optimization**: Important for balancing DA and coverage
- **Feature Engineering**: Better features improve performance
- **Ensemble Methods**: Combining models helps
- **Validation**: Proper validation prevents overfitting

## Recommendations

### For Improvement
1. **Feature Selection**: Identify most predictive features
2. **Model Tuning**: Further optimize hyperparameters
3. **Alternative Models**: Try different algorithms
4. **Longer Horizons**: Test longer prediction horizons
5. **Regime Detection**: Adapt to market conditions

### For Production
1. **Better Performance**: 58.35% DA is more promising
2. **Coverage Trade-off**: Consider coverage vs accuracy trade-off
3. **Risk Management**: Still need strict risk controls
4. **Monitoring**: Continuous performance monitoring

## Reproduction

```bash
python scripts/run_1s_improved_causal.py
```

## Files
- `test_data/reports/IMPROVED_RIGOROUS_1S_CAUSAL_ledger.csv`
- `test_data/reports/IMPROVED_RIGOROUS_1S_CAUSAL_summary.csv`

## Conclusion

The Improved Causal approach shows meaningful improvement over the rigorous benchmark, achieving 58.35% DA with 79.28% coverage. This represents a better balance between accuracy and coverage, though still not sufficient for production trading.
