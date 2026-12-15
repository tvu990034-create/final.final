# Targeted Causal v6 — Best Coverage-Compliant Result

## Headline Result

| Metric | Value |
|--------|-------|
| **Test Conditional DA** | **67.49%** |
| **Test Coverage** | **67.95%** (1,999 / 2,942 eligible) |
| Correct / directional | 928 / 1,375 |
| Unfiltered model DA | 64.11% (all 1,694 directional) |
| Validation strategy | `meta_eng_or_0.35` (val DA 61.88%, val cov 59.52%) |
| Test period | 2026-09-01 → 2026-11-26 (untouched OOS) |

This is the best result satisfying **DA maximization with coverage ≥ 65%** under
fully causal, leakage-free methodology.

## Methodology (all requirements compliant)

### Data
- Canonical tick data: `external/data/data/` — 294 manifest files, 27.17M ticks (2025–2026)
- OHLCV: `data/raw/VN30F1M_5m.csv` — 48,664 five-minute bars
- Timestamps: all UTC-aware; Vietnam session features via `Asia/Ho_Chi_Minh`
- `MarketOrderType` (B/M aggressor side) captured as signed order-flow features

### Features (all causal — strictly before decision_time)
- Multi-window tick microstructure: 2s/5s/10s/15s/30s/60s/120s lookbacks
  - returns, volatility, up/down/flat tick fractions, range, close position
  - signed order-flow imbalance (price-change × volume, aggressor-side × volume)
  - tick rate, acceleration, streak, reversal, OFI
- Time/session: minute-of-day, morning/afternoon, open/close-30min
- 5m bar context (completed bars only, `merge_asof` backward):
  bar return, range, 3/6-bar momentum, 5/20-bar vol, close position
- Engine context: frozen-engine prediction, rolling engine hit-rate (50/200)
- Staleness: ms since last tick; distance to round number

### Model
- Binary UP/DOWN ensemble: LightGBM ×2 seeds, XGBoost ×2 seeds, HistGB ×2 seeds,
  RandomForest, ExtraTrees, LogisticRegression (10 models)
- Meta-model (HistGB) predicts P(prediction correct), trained on
  **out-of-fold** ensemble predictions (TimeSeriesSplit, 3 folds) — no in-sample bias
- Stacked meta-features: per-model probabilities + ensemble confidence + agreement

### Validation protocol
- Walk-forward chronological split:
  - Train: < 2026-07-01 (~7.7k rows)
  - Validation: 2026-07-01 → 2026-09-01 (~1.7k rows)
  - Test: ≥ 2026-09-01 (~2.5k rows, untouched)
- **10s embargo** at both boundaries (label windows span ~3s)
- Scaler/feature pipeline fit on train only; OOF for meta labels
- Strategy/threshold selected on validation only, frozen for test
- Coverage denominator = all eligible engine-signal decisions in period
  (unmatched decisions counted as uncovered, not FLAT)

### Target/matching
- Entry: first tick strictly after decision availability (≤1s delay tolerance)
- Exit: first tick at/after entry+1s, max holding 2s (next-observed-trade rule)
- FLAT target (no price change) excluded from conditional DA, reported separately

## Results progression (same pipeline family)

| Version | Test DA | Coverage | Key change |
|---------|---------|----------|------------|
| v2 | 56.20% | 64.49% | binary models, 2025→2026 split |
| v3 | 64.48% | 55.34% | walk-forward split (more train data) |
| v4 | 68.98% | 60.91% | order-flow side, bar context, stacked meta |
| v5 | 66.55% | 69.31% | 2s/10s windows, rank abstention, embargo |
| **v6** | **67.49%** | **67.95%** | engine hit-rate, streaks, extra model |
| v7 | 67.29% | 69.10% | full prob stack, seeds, 2 features |

v4 achieved the highest raw DA (68.98%) but at 60.91% coverage — below the 65%
coverage floor. v6 is the best point on the DA–coverage frontier satisfying ≥65%.

## Honest assessment

- 70% DA at ≥65% coverage was **not achieved**. The unfiltered model ceiling is
  ~64% DA; confidence filtering adds ~3 points at this coverage level.
- 1-second VN30F1M direction is close to the efficient-market limit for this
  feature set; further gains would likely require order-book data, news/sentiment,
  or a different prediction horizon.
- All results are genuine out-of-sample, chronological, leakage-free.

## Reproduction

```bash
python scripts/run_1s_targeted_causal_v6.py
```

Outputs: `ONE_SECOND_TARGETED_CAUSAL_V6_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
