# Fast Causal Report

## Overview

The Fast Causal approach prioritizes computational efficiency while maintaining causal correctness.

## Methodology

### Optimizations
- **Efficient Features**: Simplified feature set for speed
- **Reduced Complexity**: Fewer models and parameters
- **Optimized Code**: Vectorized operations where possible
- **Same Validation**: Maintains rigorous validation protocol

### Data Sources
- Same as Rigorous Benchmark
- **Canonical Data**: `external/data/data/MANIFEST.csv`
- **Date Range**: 2025-09-15 to 2026-11-26

### Feature Engineering
- **Simplified Features**: Core features only
- **Faster Extraction**: Optimized feature computation
- **Causal**: Strict causal extraction maintained

## Results

### Performance Metrics
- **Conditional DA**: 55.91%
- **Coverage**: 8.64%
- **Correct Predictions**: 278
- **Directional Outcomes**: 497
- **Target FLAT**: 1,501
- **Prediction FLAT**: 4,866

### Detailed Statistics
- **Train Samples**: 3,055
- **Validation Samples**: 5,013
- **Test Samples**: 4,863
- **Feature Count**: 45
- **Models**: 4 models

### Threshold Analysis
- **Best Threshold**: 0.350
- **Validation DA**: 58.23%
- **Test DA**: 55.91%
- **Coverage**: 8.64%

## Key Findings

### Strengths
1. **Computational Efficiency**: Much faster than other approaches
2. **Still Causal**: Maintains causal correctness
3. **Reasonable Accuracy**: 55.91% DA is acceptable
4. **Simple**: Easier to understand and maintain

### Limitations
1. **Very Low Coverage**: Only 8.64% coverage
2. **High FLAT Rate**: 4,866 prediction FLATs
3. **Reduced Features**: May miss important patterns
4. **Limited Models**: Fewer models for ensemble

### Insights
- **Speed vs Accuracy**: Trade-off between speed and accuracy
- **Coverage vs DA**: Low coverage but reasonable DA
- **Feature Selection**: Simplified features still work
- **Threshold Sensitivity**: Very sensitive to threshold choice

## Recommendations

### For Improvement
1. **Balance Speed/Accuracy**: Find optimal trade-off
2. **Feature Selection**: Identify most important features
3. **Model Optimization**: Tune for better coverage
4. **Alternative Thresholds**: Explore different threshold strategies

### For Production
1. **Speed Critical**: Good for real-time applications
2. **Low Coverage**: Not suitable for high-frequency trading
3. **Resource Efficient**: Good for limited computational resources
4. **Monitoring**: Monitor for performance degradation

## Reproduction

```bash
python scripts/run_1s_fast_causal.py
```

## Files
- `test_data/reports/ONE_SECOND_FAST_CAUSAL_LEDGER.csv`
- `test_data/reports/ONE_SECOND_FAST_CAUSAL_SUMMARY.csv`

## Conclusion

The Fast Causal approach provides computational efficiency but at the cost of very low coverage (8.64%). While the 55.91% DA is reasonable, the low coverage makes it unsuitable for most trading applications. This approach is best suited for resource-constrained environments or as a baseline for comparison.
