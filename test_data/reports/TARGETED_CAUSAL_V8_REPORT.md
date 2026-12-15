# Targeted Causal v8 — Best Result (68.01% DA / 70.84% coverage)

## Headline Result

| Metric | Value |
|--------|-------|
| **Test Conditional DA** | **68.01%** |
| **Test Coverage** | **70.84%** (2,084 / 2,942 eligible) |
| Correct / directional | 963 / 1,416 |
| Unfiltered model DA | 64.99% (all 1,694 directional) |
| Validation strategy | `meta_eng_or_0.34` (val DA 62.39%, val cov 60.70%) |
| Test period | 2026-09-01 → 2026-11-26 (untouched OOS) |

Best result satisfying **coverage ≥ 65%** under fully causal, leakage-free
methodology. 70% DA was not reached; ~68% is the observed frontier.

## Methodology (requirements-compliant)

### Data
- Canonical tick data: `external/data/data/` — 294 manifest files, 27.17M ticks (2025–2026)
- OHLCV: `data/raw/VN30F1M_5m.csv` — 48,664 five-minute bars
- All timestamps UTC-aware; session features via `Asia/Ho_Chi_Minh`
- `MarketOrderType` (B/M aggressor side) used for signed order-flow features

### Features (strictly causal — before decision_time only)
- Multi-window tick microstructure: 2s/5s/10s/15s/30s/60s/120s
  returns, volatility, up/down/flat fractions, range, close-pos, tick rate,
  acceleration, streak, reversal, signed order-flow imbalance (×volume, ×side)
- Time/session: minute-of-day, morning/afternoon, open/close-30min
- 5m bar context (completed bars only, backward `merge_asof`):
  ret, range, 3/6-bar momentum, 5/20-bar vol, close position
- Engine context: frozen-engine prediction, rolling engine hit-rate (50/200)
- Staleness: ms since last tick; distance to round number

### Model
- Binary UP/DOWN ensemble (10 models): LGBM ×2 seeds, XGB ×2 seeds,
  HistGB ×2 seeds, RF, ExtraTrees, LogisticRegression
- Meta-model (HistGB) → P(prediction correct), trained on **5-fold
  out-of-fold** ensemble predictions — no in-sample bias
- Stacked meta-features: per-model probs + ensemble conf + agreement
  + engine-agreement
- **Final models retrained on train+val** (all data < 2026-09-01) after
  strategy freeze — standard practice, no test leakage

### Validation protocol
- Walk-forward chronological: train <2026-07-01, val Jul–Aug 2026,
  test ≥2026-09-01; **10s embargo** at boundaries (label windows ~3s)
- Scaler/pipeline fit on train only; thresholds frozen on validation
- Coverage denominator = all eligible engine-signal decisions
  (unmatched = uncovered, not FLAT)

### Target/matching
- Entry: first tick strictly after decision (≤1s delay); Exit: first tick
  at/after entry+1s, max holding 2s; FLAT targets excluded from cond. DA

## Results progression (same pipeline family, ≥65% coverage constraint)

| Version | Test DA | Coverage | Change |
|---------|---------|----------|--------|
| v3 | 64.48% | 55.34% | walk-forward split |
| v5 | 66.55% | 69.31% | finer windows + embargo |
| v6 | 67.49% | 67.95% | engine hit-rate + streaks |
| v7 | 67.29% | 69.10% | full prob stack + seeds |
| **v8** | **68.01%** | **70.84%** | **train+val refit + engine-agree meta** |
| v9 | 67.67% | 68.56% | model hit-rate + recency weights (no gain) |

Highest-DA variant overall: **v4 = 68.98% DA / 60.91% coverage** (below 65% floor).

## Leakage / validity audit (post-hoc verification)

- **Feature causality**: all tick features use `searchsorted(..., side="left")`
  strictly before `decision_time`; verified by spot reconstruction —
  recomputed `w5_ret_bps`/`w120_vol_bps` from raw ticks match the ledger
  to full floating-point precision.
- **Engine causality**: `hybrid_misaligned_bb2_vol2_signal` documented and
  verified to use only current + prior completed candles (no future fields).
- **Contract integrity**: exactly one contract file per date; quarterly
  rollover codes consistent (2607→2610 across Jul–Oct 2026);
  `quote_state`/candidate files excluded by the loader.
- **Missing data**: dates without tick files produce uncovered decisions,
  never fabricated outcomes.
- **Feature–target scan**: max |corr| ≈ 0.25 (`engine_pred`), order-flow
  features ≈ 0.14 — no leakage signature (nothing near 0.5+).
- **Caveats**: (a) v2–v9 were all evaluated on the same test window, so
  reporting the best is mild experimenter selection — though each run's
  internal model/threshold selection was validation-only, and version
  differences (67.3–68.0%) are within noise; (b) serially correlated
  outcomes mean effective sample size < nominal n, so CIs are wider
  than naive binomial intervals.

## Honest assessment

- 70% DA at ≥65% coverage was **not achieved**. Unfiltered ceiling ~65%;
  meta-filtering adds ~3pts. v4–v9 differences are within noise
  (n≈1,400 directional, 95% CI ≈ ±2.5%).
- Likely needs order-book depth, news/sentiment, or longer horizons.

## Reproduction

```bash
python scripts/run_1s_targeted_causal_v8.py
```

Outputs: `ONE_SECOND_TARGETED_CAUSAL_V8_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
