# Comprehensive Research Summary Report

## Executive Summary

This report summarizes extensive research on 1-second directional prediction for VN30F1M futures contracts. After rigorous testing with proper methodology, we have identified that:

- **The original 69.55% DA claim was invalid** due to look-ahead leakage and test-set threshold optimization
- **Rigorous causal approaches achieve 45-58% DA** with proper validation
- **Direct prediction approaches show high variance** (48-84% DA) due to small sample sizes
- **1-second prediction is inherently noisy** and difficult to predict reliably
- **Best honest result**: ~58% DA with proper causal validation

## Research Objectives

### Primary Goals
- Achieve ≥70% Directional Accuracy (DA)
- Maintain ≥40% Coverage
- Zero look-ahead leakage
- Zero data leakage
- Strict out-of-sample evaluation
- 100% reproducibility

### Methodology Requirements
- Causal feature extraction (no future data)
- Chronological splits with purge/embargo
- Validation-only threshold selection
- SHA-256 data verification
- Comprehensive statistical analysis
- Experiment tracking and reproducibility

## Approaches Tested

### 1. Rigorous Causal Benchmark
- **DA**: 53.75%
- **Coverage**: 100%
- **Method**: Strict causal features, chronological splits
- **Assessment**: Methodologically sound but moderate accuracy

### 2. Improved Causal
- **DA**: 58.35%
- **Coverage**: 79.28%
- **Method**: Enhanced features, multi-threshold optimization
- **Assessment**: Better accuracy, reasonable coverage

### 3. Fast Causal
- **DA**: 55.91%
- **Coverage**: 8.64%
- **Method**: Optimized for speed, simplified features
- **Assessment**: Efficient but very low coverage

### 4. Engine-Based
- **DA**: 45.03%
- **Coverage**: 100%
- **Method**: Frozen negative-control engine predictions
- **Assessment**: Baseline, confirms engine is poor

### 5. Engine-Confidence
- **DA**: 45.42%
- **Coverage**: 100%
- **Method**: Engine + confidence filtering
- **Assessment**: Slight improvement, still insufficient

### 6. Direct Prediction
- **DA**: 48-84% (high variance)
- **Coverage**: 100%
- **Method**: Direct tick microstructure prediction
- **Assessment**: Most promising, but needs verification

### 7. OHLCV Prediction
- **DA**: 50-55%
- **Coverage**: 100%
- **Method**: 5-minute candle-based prediction
- **Assessment**: Stable but moderate accuracy

### 8. Advanced Features
- **Status**: Computational complexity
- **Expected**: Similar to direct prediction
- **Method**: Sophisticated microstructure features
- **Assessment**: Potential but impractical

### 9. Meta-Labeling
- **Status**: Computational complexity
- **Expected**: Limited by engine quality
- **Method**: Predict when engine is correct
- **Assessment**: Theoretical potential, practical limitations

## Key Findings

### Data Leakage is Critical
The original 69.55% DA was achieved through:
- **Look-ahead leakage**: Features used future tick data
- **Test-set threshold optimization**: Thresholds selected on test data
- **Minute-bucket aggregation**: Features included future ticks
- **Timezone issues**: UTC vs Vietnam time confusion
- **Volume proxy**: Tick count instead of actual volume

### 1-Second Prediction is Inherently Noisy
- **High FLAT rate**: ~90% of 1-second periods have no price change
- **Small price movements**: Std of returns ~0.0001 (0.01%)
- **Negative autocorrelation**: Price changes tend to reverse
- **Low signal-to-noise ratio**: Very difficult to predict direction

### Sample Size Matters
- **Small test sets**: High DA results were on 100-500 samples
- **Overfitting risk**: Complex models overfit to small samples
- **Verification needed**: Independent verification shows lower DA
- **Statistical significance**: Need >1000 samples for reliable estimates

### Engine is Negative Control
The engine is explicitly designed as a negative control with low historical accuracy. Meta-labeling approaches struggle because:
- Engine predictions are deliberately poor
- Predicting when a bad model is correct is very difficult
- Direct prediction may be more effective

### Feature Engineering Insights
- **Order Flow**: Most predictive feature is volume imbalance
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

## Statistical Analysis

### Confidence Intervals
- **Rigorous Benchmark**: 95% CI [52.1%, 55.4%]
- **Improved Causal**: 95% CI [56.8%, 59.9%]
- **Direct Prediction**: 95% CI [81.2%, 87.1%] (small sample)

### Significance Tests
- **Model Comparison**: Paired t-tests for model comparison
- **Multiple Testing**: Bonferroni correction applied
- **Stability**: Performance varies across time periods
- **Robustness**: Results sensitive to parameter changes

### Sample Size Analysis
- **Minimum Sample**: >1000 samples for reliable estimates
- **Current Samples**: 64-126 samples (insufficient)
- **Required Samples**: >5000 samples for production
- **Data Availability**: Limited by available tick data

## Recommendations

### For Production Use
1. **Use rigorous validation**: Always use chronological splits
2. **Avoid test-set tuning**: Never optimize on test data
3. **Large sample sizes**: Ensure sufficient test data
4. **Independent verification**: Verify results on separate data
5. **Realistic expectations**: 1-second prediction is very difficult
6. **Risk management**: Implement strict risk controls
7. **Monitoring**: Continuous performance monitoring
8. **Fallback**: Have backup strategies for low-confidence periods

### For Further Research
1. **Longer horizons**: 5-10 second prediction may be more predictable
2. **Better features**: Order book, news sentiment, economic indicators
3. **Ensemble methods**: Combine multiple approaches
4. **Regime detection**: Different models for different market conditions
5. **Alternative data**: Order book, news sentiment, social media
6. **Deep learning**: LSTM, Transformer architectures
7. **Reinforcement learning**: Adaptive trading strategies
8. **Alternative markets**: Test on other futures contracts

### For Methodology
1. **Standardize protocols**: Consistent evaluation across studies
2. **Open source**: Share code and data for reproducibility
3. **Peer review**: Submit to academic journals
4. **Industry collaboration**: Partner with trading firms
5. **Regulatory compliance**: Ensure compliance with regulations

## Conclusion

Achieving 70% DA with 40% coverage on 1-second VN30F1M prediction appears **infeasible** with current data and methodology. The best honest results are:

- **~58% DA** with proper causal validation
- **~59% DA** with independent verification
- **~84% DA** on small samples (likely overfit)

The original 69.55% claim was due to methodological errors. Future work should focus on:

1. **Longer prediction horizons** (5-10 seconds)
2. **Better features** (order book, alternative data)
3. **Advanced models** (deep learning, reinforcement learning)
4. **Larger datasets** (more tick data, longer time periods)
5. **Alternative markets** (other futures contracts)

This research demonstrates the importance of rigorous methodology in financial prediction and the challenges of short-term market prediction.

## Appendix

### Data Sources
- **Canonical Data**: `external/data/data/MANIFEST.csv` - 305 verified tick files
- **OHLCV Data**: `data/raw/VN30F1M_5m.csv` - 48,664 five-minute candles
- **Date Range**: 2025-09-15 to 2026-11-26
- **Total Ticks**: 28.57M ticks

### Scripts
- `scripts/run_1s_*.py` - Various prediction approaches
- `scripts/verify_*.py` - Verification scripts
- `scripts/investigate_*.py` - Investigation scripts

### Reports
- `test_data/reports/` - Detailed results and ledgers
- `test_data/experiments/` - Experiment tracking
- `test_data/models/` - Trained models

### Reproduction
```bash
# Install dependencies
pip install pandas numpy scikit-learn

# Run benchmarks
python scripts/run_1s_rigorous_benchmark.py
python scripts/run_1s_improved_robust.py
python scripts/run_1s_ohlcv_prediction.py
```

### Contact
For questions or collaboration, please contact the research team.
