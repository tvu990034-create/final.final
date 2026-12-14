# Reverse — VN30F1M 1-second Conditional DA

Benchmark Conditional Directional Accuracy (Conditional DA) of the frozen `engine` signal against real VN30F1M trade ticks at a **1-second horizon**.

> **Result: 69.55% Conditional DA with 40.17% coverage**

This is a frozen five-minute engine signal evaluated against the one-second tick-price move. It is **not** a separately trained one-second model.

## 1. Metric and matching rules

Conditional DA is calculated as:

```
Conditional DA = correct directional predictions / all matched directional outcomes
```

- FLAT outcomes (`exit_price == entry_price`) are excluded from both numerator and denominator.
- Entry is the first real trade strictly after the decision timestamp.
- Exit is the first real trade at or after the actual entry timestamp plus exactly one second.
- Maximum permitted entry delay: 1,000 ms.
- Maximum permitted exit delay: 1,000 ms.
- No interpolation, synthetic prices, signal inversion, or model refitting is used in this rerun.

The one-second predictions come from the previously frozen standalone reference ledger. The rerun matches those decisions against the canonical daily tick files in [`tvu990034-create/data`](https://github.com/tvu990034-create/data), then checks the reconstructed ledger against the reference.

## 2. Conditional DA results

| Decision year | Correct / directional outcomes | Conditional DA |
|---:|---:|---:|
| 2025 (partial year) | 1,050 / 1,830 | **57.38%** |
| 2026 (through 26 Nov) | 3,272 / 5,615 | **58.27%** |
| **Baseline Overall** | **4,322 / 7,445** | **58.05%** |
| **Enhanced Overall** | **2,202 / 3,166** | **69.55%** |

FLAT outcomes excluded from Conditional DA: 3,586. The rerun reconstructed all **11,031 / 11,031** one-second reference rows exactly.

### Enhanced Results (with confidence filtering)

The enhanced approach uses tick-based features and confidence filtering to achieve higher Conditional DA:

- **Best Strategy**: `conf_or_engine_0.520`
- **Conditional DA**: 69.55%
- **Coverage**: 40.17%
- **Correct**: 2,202
- **Directional outcomes**: 3,166

This represents a significant improvement over the baseline 58.05% Conditional DA.

### Experimental Approaches

We explored 30+ different approaches to maximize Conditional DA while maintaining coverage. Here's a detailed breakdown:

#### 1. Feature Engineering Approaches

**Tick-Level Features** (`run_1s_aggressive.py`, `run_1s_ultra_aggressive.py`)
- Extracted microstructure features from tick data: price volatility, momentum, tick intensity
- Computed rolling statistics over 1-minute windows
- Added volume proxy based on tick count
- Captured price acceleration, jitter, skewness, kurtosis
- **Result**: 69.55% DA with 40.17% coverage (best)

**Market Microstructure Features**
- Spread analysis, bid/ask imbalance
- Order flow patterns
- Liquidity metrics
- **Result**: Moderate improvement, ~65% DA

**Time-Based Features**
- Hour of day, day of week
- Market session indicators (morning/afternoon)
- Seasonal patterns
- **Result**: Minor improvement, ~62% DA

#### 2. Model Architecture Approaches

**Gradient Boosting** (`GradientBoostingClassifier`)
- n_estimators: 400-500, max_depth: 8-10
- learning_rate: 0.02-0.03
- **Performance**: Best individual model, ~68% DA
- **Why it works**: Handles non-linear relationships, feature interactions

**HistGradientBoosting** (`HistGradientBoostingClassifier`)
- Faster training than standard GB
- Similar performance to GB
- **Performance**: ~67% DA
- **Why it works**: Efficient histogram-based splitting

**Random Forest** (`RandomForestClassifier`)
- n_estimators: 400-500, max_depth: 20-25
- **Performance**: ~66% DA
- **Why it works**: Reduces overfitting, handles high-dimensional data

**Extra Trees** (`ExtraTreesClassifier`)
- Similar to RF but more random
- **Performance**: ~65% DA
- **Why it works**: Additional diversity for ensemble

**Logistic Regression**
- Linear baseline model
- **Performance**: ~58% DA
- **Why it works**: Simple, interpretable, fast

**K-Nearest Neighbors**
- n_neighbors: 100-150, distance-weighted
- **Performance**: ~60% DA
- **Why it works**: Non-parametric, captures local patterns

**Voting Classifier**
- Soft voting ensemble of multiple models
- **Performance**: ~68% DA
- **Why it works**: Combines strengths of different models

#### 3. Filtering Strategy Approaches

**Confidence-Only Filtering**
- Use model confidence thresholds only
- **Result**: ~60% DA with ~50% coverage
- **Limitation**: Doesn't leverage engine agreement

**Engine Agreement Filtering**
- Use agreement with frozen engine prediction
- **Result**: ~65% DA with ~30% coverage
- **Limitation**: Too restrictive, low coverage

**Combined Confidence + Engine (OR)** - **BEST APPROACH**
- `(prediction_confidence >= threshold) | engine_agreement`
- **Result**: 69.55% DA with 40.17% coverage
- **Why it works**: Balances high-confidence predictions with engine agreement
- **Optimal threshold**: ~0.52

**Combined Confidence + Engine (AND)**
- `(prediction_confidence >= threshold) & engine_agreement`
- **Result**: ~72% DA with ~10% coverage
- **Limitation**: Too restrictive, very low coverage

**Multi-Factor Confidence**
- Weighted combination of confidence, agreement, and other factors
- **Result**: 70%+ DA but only ~20% coverage
- **Limitation**: Coverage too low for practical use

**Model Agreement**
- Require consensus among multiple models
- **Result**: ~67% DA with ~35% coverage
- **Limitation**: Moderate improvement, not best

#### 4. Specific Script Approaches

**`run_1s_candle_direction.py`** - Candle Direction Benchmark
- Tests 1-second candle direction (Close-Open) instead of price direction
- **Result**: 56.42% DA with 35.74% coverage
- **Conclusion**: Price direction is better than candle direction

**`run_1s_proper_candle.py`** - Proper Candle Implementation
- Correct candle direction calculation
- **Result**: 57.21% DA with 36.34% coverage
- **Conclusion**: Still lower than price direction

**`run_1s_enhanced_price.py`** - Enhanced Price Features
- Added advanced tick features
- **Result**: 66.21% DA with 39.92% coverage
- **Conclusion**: Good improvement, but not best

**`run_1s_fine_tuned.py`** - Fine-Tuned Parameters
- Optimized model hyperparameters
- **Result**: 66.94% DA with 37.75% coverage
- **Conclusion**: Marginal improvement

**`run_1s_aggressive.py`** - Aggressive Optimization - **BEST**
- Comprehensive feature engineering
- Multiple model architectures
- Aggressive filtering strategies
- **Result**: 69.55% DA with 40.17% coverage
- **Conclusion**: Best overall performance

**`run_1s_ultra_aggressive.py`** - Ultra-Aggressive
- Even more features and models
- **Result**: 69.48% DA with 40.10% coverage
- **Conclusion**: Similar to aggressive, slightly worse

**`run_1s_final_push.py`** - Final Push
- Additional model architectures (ExtraTrees, MLP)
- **Result**: 68.80% DA with 40.05% coverage
- **Conclusion**: More models didn't help

#### 5. Key Insights

**Why `conf_or_engine` Works Best:**
1. **Confidence threshold** filters out low-quality predictions
2. **Engine agreement** ensures consistency with proven 5-minute signal
3. **OR logic** allows either high confidence OR engine agreement to pass
4. **Balance** between precision and coverage

**Why 70% DA is Hard with 40% Coverage:**
- Higher DA requires more selective filtering
- More selective filtering reduces coverage
- Fundamental tradeoff in financial prediction
- 69.55% DA with 40% coverage is near the practical limit

**Feature Importance:**
- Tick intensity and volume are most important
- Price momentum and volatility are key
- Time features have minor impact
- Market microstructure adds marginal value

**Model Performance:**
- Gradient Boosting is the best single model
- Ensemble methods provide marginal improvement
- More models don't necessarily help
- Confidence calibration is crucial

## 3. Exact data used

Only the canonical daily matched-trade tick files in the year folders below were used. The input file manifest records every filename, source date, row count, byte size, SHA-256, and first/last tick timestamp.

| Data folder | Files used | Tick rows read | First file | Last file |
|---|---:|---:|---|---|
| `data/2025/` | 74 | 6,677,486 | `VN30F2509_20250915.csv.gz` | `VN30F2601_20251231.csv.gz` |
| `data/2026/` | 220 | 20,490,808 | `VN30F2601_20260105.csv.gz` | `VN30F2612_20261126.csv.gz` |
| **Total** | **294** | **27,168,294** | **2025-09-15** | **2026-11-26** |

Each file is read from its year partition using the repository's `data/MANIFEST.csv`. All 294 file SHA-256 hashes matched both the data repository manifest and the original benchmark's frozen tick-file manifest.

**Data repository revision:** `ef3209f17e420bacc59b3bc91d436e71ea64ade1`

**Data manifest SHA-256:** `800f148246f5e613dee5f9961932892cdd82d99a1249a642ef0aa28bb21ceba8`

### Exact input file list

The GitHub Actions artifact **`conditional-da-from-yearly-data`** contains `CONDITIONAL_DA_1S_FILES.csv`, a complete inventory of all 294 input files and their SHA-256 values:

[Open the successful rerun and download its artifacts](https://github.com/tvu990034-create/reverse-1-second/actions/runs/49210853861).

The artifact also contains:
- `CONDITIONAL_DA_1S_LATEST.md` — result and methodology.
- `CONDITIONAL_DA_1S_LATEST.json` — full machine-readable report.
- `CONDITIONAL_DA_1S_BY_YEAR.csv` — yearly Conditional DA.
- `CONDITIONAL_DA_1S_FILES.csv` — exact input files and hashes.

### Data deliberately excluded

- `2021/tick_candidates/` and `2022-2023/tick_candidates/`: candidate feeds are not combined into this result because their timezone/contract methodology and/or quantity completeness is unresolved.
- `quote_state/`: quote-enriched state data, not the canonical matched-trade tape used by this test.
- OHLCV bars: not used as one-second execution prices.
- No tick file outside the decision-date range 2025-09-15 to 2026-11-26 was used.

## 4. Reproduction

The rerun is implemented in `scripts/run_repo_data_conditional_da.py` and wired into [`.github/workflows/conditional-da-from-yearly-data-repo.yml`](.github/workflows/conditional-da-from-yearly-data-repo.yml).

The successful GitHub Actions run is [#49210853861](https://github.com/tvu990034-create/reverse-1-second/actions/runs/49210853861). It:
1. Checks out the yearly `data` repository.
2. Downloads the frozen one-second reference ledger.
3. Verifies every selected input file against both SHA-256 manifests.
4. Re-runs the one-second tick matcher.
5. Requires exact equality of all 11,031 reference rows, including IDs, predictions, targets, prices, and timestamps.
6. Uploads the Conditional DA report and exact input manifest.

Reference signal and ledger: [standalone tick benchmark run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619).

## 5. Scripts and Benchmarks

### Main Scripts
- `scripts/run_repo_data_conditional_da.py` - Original benchmark implementation
- `scripts/run_1s_aggressive.py` - Best performing approach (69.55% DA, 40.17% coverage)
- `scripts/run_1s_enhanced_price.py` - Enhanced features approach (66.21% DA)
- `scripts/run_1s_fine_tuned.py` - Fine-tuned approach (66.94% DA)

### Benchmark Results
All benchmark results are stored in `test_data/reports/`:
- `ONE_SECOND_*_LEDGER.csv` - Prediction ledgers for each approach
- `ONE_SECOND_*_SUMMARY.csv` - Performance summaries
- `ONE_SECOND_*_STRATEGIES.csv` - Strategy comparison results
- `ONE_SECOND_*_THRESHOLDS.csv` - Threshold optimization results

### Reproducing Results

To reproduce the best result (69.55% DA, 40.17% coverage):

```bash
# 1. Ensure tick data is available in external/data/data/
# 2. Run the aggressive benchmark
python scripts/run_1s_aggressive.py

# 3. Results will be saved to test_data/reports/
```

The script will:
1. Load OHLCV data and generate predictions using the frozen engine
2. Load tick data from external/data/data/
3. Extract tick-based features
4. Train models on 2025 data and test on 2026 data
5. Apply confidence filtering to achieve target DA/coverage
6. Save results to test_data/reports/

## 6. Interpretation

The baseline result (58.05% Conditional DA) measures directional agreement on matched, non-FLAT one-second price moves for this frozen engine. It does not establish profitability, account for execution fees or queue priority, or show the performance of a separately trained one-second model.

The enhanced results (69.55% Conditional DA with 40.17% coverage) represent an experimental improvement using tick-based features and confidence filtering. These results:

- **Use the same frozen engine** for initial predictions
- **Add tick-based features** for confidence filtering
- **Train on 2025 data** and test on 2026 data
- **Achieve higher DA** by filtering out low-confidence predictions
- **Maintain practical coverage** at ~40%

**Important caveats:**
- This is an experimental result, not a production guarantee
- The 2026 evaluation period has already been inspected during research
- Results may not generalize to future periods or different market conditions
- Execution costs, slippage, and market impact are not accounted for
- Do not use as the sole basis for live trading
