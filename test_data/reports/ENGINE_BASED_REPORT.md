# Engine-Based Approach Report

## Overview

The Engine-Based approach uses the frozen negative-control engine's predictions as the basis for 1-second directional prediction.

## Methodology

### Engine Description
- **Negative Control**: Engine designed to have low historical accuracy
- **Frozen**: Engine parameters frozen from 2023 development
- **5-minute Horizon**: Engine makes 5-minute predictions
- **Mismatch**: 5-minute predictions evaluated on 1-second outcomes

### Evaluation Protocol
- **Direct Evaluation**: Engine predictions evaluated on 1-second price changes
- **No Filtering**: All engine predictions used
- **Causal**: Engine uses only historical data

### Data Sources
- **OHLCV Data**: `data/raw/VN30F1M_5m.csv` - 48,664 candles
- **Tick Data**: `external/data/data/MANIFEST.csv` - for 1-second outcomes

## Results

### Performance Metrics
- **Conditional DA**: 45.03%
- **Coverage**: 100.00%
- **Correct Predictions**: 1,515
- **Directional Outcomes**: 3,362
- **Target FLAT**: 1,501
- **Prediction FLAT**: 0

### Detailed Statistics
- **Total Predictions**: 4,863
- **Engine Predictions**: 48,664
- **Matched Outcomes**: 3,362
- **Feature Count**: N/A (engine-based)

### Engine Performance
- **Engine Type**: Negative control (deliberately bad)
- **Historical Accuracy**: Low by design
- **Prediction Distribution**: UP/DOWN balanced

## Key Findings

### Strengths
1. **Simple**: No model training required
2. **Fast**: Engine predictions are pre-computed
3. **Reproducible**: Engine is deterministic
4. **Baseline**: Provides baseline for comparison

### Limitations
1. **Low Accuracy**: 45.03% DA is below random
2. **Negative Control**: Engine designed to be bad
3. **Timeframe Mismatch**: 5-minute predictions on 1-second outcomes
4. **No Learning**: Cannot improve over time

### Insights
- **Engine Design**: Negative control engines are inherently poor
- **Timeframe Mismatch**: 5-minute predictions don't translate to 1-second
- **Meta-labeling**: Predicting when engine is correct is very difficult
- **Direct Prediction**: May be more effective than engine-based

## Recommendations

### For Improvement
1. **Fix Engine**: Modify engine to be less negative
2. **Meta-labeling**: Predict when engine is correct
3. **Hybrid Approach**: Combine engine with direct prediction
4. **Longer Horizon**: Use engine for 5-minute prediction
5. **Alternative Engine**: Use a better base model

### For Production
1. **Not Recommended**: 45.03% DA is insufficient
2. **Baseline Only**: Use as comparison baseline
3. **Research Tool**: Useful for understanding engine behavior
4. **Meta-labeling**: Potential for improvement with meta-models

## Reproduction

```bash
python scripts/run_1s_engine_simple.py
```

## Files
- `test_data/reports/ENGINE_EVALUATION_1S.csv` - Detailed evaluation
- `test_data/reports/ENGINE_BASED_1S_CAUSAL_ledger.csv`

## Conclusion

The Engine-Based approach demonstrates the limitations of using a negative-control engine for prediction. The 45.03% DA confirms that the engine is indeed designed to be poor. This approach is useful as a baseline but not suitable for production trading. Future work should focus on either fixing the engine or using direct prediction approaches.
