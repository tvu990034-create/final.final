# Engine-Confidence Approach Report

## Overview

The Engine-Confidence approach combines engine predictions with confidence-based filtering to improve directional accuracy.

## Methodology

### Confidence Filtering
- **Engine Predictions**: Base predictions from frozen engine
- **Confidence Model**: ML model to predict when engine is correct
- **Threshold Selection**: Validation set only
- **Filtering**: Low-confidence predictions marked as FLAT

### Feature Engineering
- **Tick Features**: Microstructure features from tick data
- **Engine Features**: Engine prediction as feature
- **Meta-labeling**: Predict probability of engine correctness
- **Causal**: Strict causal extraction

### Data Sources
- **OHLCV Data**: For engine predictions
- **Tick Data**: For confidence features
- **Canonical Data**: `external/data/data/MANIFEST.csv`

## Results

### Performance Metrics
- **Conditional DA**: 45.42%
- **Coverage**: 100.00%
- **Correct Predictions**: 1,527
- **Directional Outcomes**: 3,362
- **Target FLAT**: 1,501
- **Prediction FLAT**: 1,432

### Detailed Statistics
- **Confidence Threshold**: 0.300
- **Validation DA**: 37.15%
- **Test DA**: 45.42%
- **Feature Count**: 70
- **Models**: 6 models ensemble

### Confidence Analysis
- **High Confidence**: Predictions with confidence > 0.300
- **Low Confidence**: Predictions filtered as FLAT
- **Engine Agreement**: Confidence OR engine agreement

## Key Findings

### Strengths
1. **Improved DA**: 45.42% vs 45.03% for engine-based
2. **Confidence Filtering**: Can improve accuracy
3. **Meta-labeling**: Predicts when engine is correct
4. **Maintains Coverage**: 100% coverage maintained

### Limitations
1. **Still Low**: 45.42% DA is still insufficient
2. **Engine Limitations**: Negative control engine is fundamentally poor
3. **Meta-labeling Difficulty**: Predicting when bad model is correct is hard
4. **Complexity**: More complex than direct approaches

### Insights
- **Confidence Helps**: Some improvement from confidence filtering
- **Engine Quality**: Engine quality is the main limitation
- **Meta-labeling**: Works but limited by engine quality
- **Feature Importance**: Tick features help predict engine correctness

## Recommendations

### For Improvement
1. **Better Engine**: Use a better base model
2. **Direct Prediction**: May be more effective than engine-based
3. **Hybrid Approach**: Combine engine with direct prediction
4. **Feature Engineering**: Better features for confidence model
5. **Longer Horizon**: Use longer prediction horizons

### For Production
1. **Not Recommended**: 45.42% DA is still insufficient
2. **Research Tool**: Useful for understanding meta-labeling
3. **Baseline**: Provides baseline for comparison
4. **Hybrid**: Consider hybrid approaches

## Reproduction

```bash
python scripts/run_1s_engine_confidence_optimized.py
```

## Files
- `test_data/reports/ENGINE_CONFIDENCE_OPTIMIZED_1S_CAUSAL_ledger.csv`
- `test_data/reports/ENGINE_CONFIDENCE_OPTIMIZED_1S_CAUSAL_summary.csv`

## Conclusion

The Engine-Confidence approach shows that confidence filtering can provide some improvement over pure engine predictions, but the fundamental limitation of the negative-control engine remains. The 45.42% DA is still insufficient for production trading. This approach demonstrates the challenges of meta-labeling with a poor base model.
