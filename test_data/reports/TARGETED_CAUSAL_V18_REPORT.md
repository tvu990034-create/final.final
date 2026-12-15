# Targeted Causal v18 — Expected-Value Regression Variant

Goal (research loop): >=80% OOS coverage AND >=70% OOS DA simultaneously.

## Result (test window, post-2026-09-01)

| Metric | v18 | v17 | Target |
|--------|-----|-----|--------|
| Conditional DA | 66.13% | 66.13% | >=70% FAIL |
| Coverage | 85.45% | 85.45% | >=80% PASS |
| Unfiltered DA | 66.00% | 66.00% | — |

Identical outcome to v17: strategy `comb0.5_0.37` re-selected.

## What was added

Three regressors (LGBM/XGB/HistGB) predicting the signed 1-second price
move in bps, trained on train split (all matched rows, flats=0), refit
on train+val for test. New strategy families: `regabs_*` (expected-move
magnitude filters), `meta_regabs_*`, and `rreg` (rank by
meta_conf_pct × |reg_bps|_pct).

## Why it failed

- `rreg_0.940` val DA 60.29% vs `rmeta_0.940` 60.32% — expected-value
  ranking is statistically identical to P(correct) ranking; the
  regressors learned nothing the classifiers did not already encode.
- `regabs`/`meta_regabs` strategies only produce coverage <5% — predicted
  moves are small; no usable operating point at high coverage.

## Status

Two distinct new paradigms tried this loop (microstructure features v17,
expected-value regression v18): both confirm the ~66%-at-80%-coverage /
~70%-at-56%-coverage frontier. Joint target remains infeasible on this
dataset. v15 stays canonical.
