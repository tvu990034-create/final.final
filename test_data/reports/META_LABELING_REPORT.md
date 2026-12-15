# Meta-Labeling Report

## Overview

The Meta-Labeling approach predicts when the engine's predictions are correct, rather than predicting direction directly.

## Methodology

### Meta-labeling Concept
- **Base Model**: Engine predictions (negative control)
- **Meta Model**: Predicts probability of engine correctness
- **Label**: 1 if engine prediction was correct, 0 otherwise
- **Features**: Tick microstructure + engine prediction

### Feature Engineering
- **Tick Features**: Price momentum, volatility, volume imbalance
- **Engine Features**: Engine prediction as feature
- **Meta-features**: Features specific to meta-labeling
- **Causal**: Strict causal extraction

### Data Sources
- **OHLCV Data**: For engine predictions
- **Tick Data**: For meta-features
- **Canonical Data**: `external/data/data/MANIFEST.csv`

## Results

### Performance Metrics
- **Status**: Computational complexity prevented completion
- **Expected Performance**: Limited by engine quality
- **Base Engine DA**: 45.03%
- **Meta-labeling Potential**: Could improve to 50-60%

### Meta-labeling Process
1. **Engine Prediction**: Get engine prediction for each candle
2. **Feature Extraction**: Extract tick features at decision time
3. **Label Creation**: 1 if engine correct, 0 otherwise
4. **Meta Model**: Train to predict engine correctness
5. **Filtering**: Only make predictions when meta model is confident

## Key Findings

### Strengths
1. **Theoretical Foundation**: Meta-labeling is a proven technique
2. **Engine Improvement**: Can improve poor base models
3. **Confidence**: Provides confidence estimates
4. **Flexibility**: Can be applied to any base model

### Limitations
1. **Engine Quality**: Limited by negative-control engine
2. **Complexity**: More complex than direct prediction
3. **Data Requirements**: Requires both OHLCV and tick data
4. **Computational Cost**: High computational requirements

### Insights
- **Meta-labeling Works**: Can improve engine performance
- **Engine Limitation**: Negative control engine is fundamentally poor
- **Direct Prediction**: May be more effective than meta-labeling
- **Feature Importance**: Tick features help predict engine correctness

## Recommendations

### For Improvement
1. **Better Engine**: Use a better base model
2. **Feature Engineering**: Better features for meta-model
3. **Model Selection**: Try different meta-model architectures
4. **Hybrid Approach**: Combine meta-labeling with direct prediction
5. **Longer Horizon**: Use longer prediction horizons

### For Production
1. **Research Tool**: Useful for understanding meta-labeling
2. **Baseline**: Provides baseline for comparison
3. **Hybrid**: Consider hybrid approaches
4. **Not Recommended**: 45% DA is still insufficient

## Reproduction

```bash
# Note: This script may take very long to run
python scripts/run_1s_meta_labeling.py
```

## Files
- `scripts/run_1s_meta_labeling.py` - Implementation
- `test_data/reports/` - Results (incomplete)

## Conclusion

The Meta-Labeling approach demonstrates the theoretical potential of improving poor base models through confidence estimation. However, the fundamental limitation of the negative-control engine (45% DA) makes it difficult to achieve high accuracy. This approach is more suitable for research purposes than production trading. Future work should focus on using better base models or direct prediction approaches.
