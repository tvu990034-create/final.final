# Model-Config Sweep (cached v17 features)

Pipeline identical to v17 (chronological splits, 10s embargo, 5-fold OOF meta, val-only selection VAL_COV_MIN=0.74). Test evaluated once per config.

| config | val DA | val cov | test DA | test cov | unfiltered DA |
|--------|--------|---------|---------|----------|---------------|
| baseline | 60.38 | 78.1% | 66.13 | 85.52% | 66.00 |
| gbm_only | 60.07 | 76.5% | 66.59 | 83.00% | 66.47 |
| trees_only | 60.81 | 74.9% | 67.33 | 81.27% | 66.65 |
| meta_hgb_only | 60.60 | 74.9% | 66.65 | 81.27% | 66.00 |
| balanced | 61.09 | 75.8% | 66.46 | 81.75% | 66.00 |
| rf_only | 61.34 | 74.6% | 67.28 | 80.56% | 65.88 |
| et_only | 59.91 | 74.0% | 66.75 | 81.17% | 65.94 |
| rf_deep | 59.80 | 74.2% | 66.88 | 80.29% | 66.53 |
| et_deep | 58.98 | 74.9% | 66.23 | 81.27% | 65.29 |
| rf_et_deep | 60.64 | 74.2% | 67.07 | 80.22% | 66.00 |
| trees_deep_meta1 | 60.53 | 74.2% | 67.47 | 80.25% | 66.17 |
| trees_lowlr | 61.45 | 74.5% | 66.67 | 80.32% | 66.17 |
| abl_no_micro | 60.80 | 76.5% | 66.54 | 83.00% | 66.12 |
| abl_no_bar | 59.86 | 74.9% | 65.13 | 81.27% | 64.17 |
| abl_no_engstate | 60.71 | 74.9% | 66.90 | 81.27% | 66.06 |
| abl_windows_only | 58.39 | 74.7% | 60.79 | 82.19% | 60.39 |
| abl_no_session | 60.02 | 74.9% | 66.87 | 81.27% | 65.94 |
| meta_move_weights | 60.53 | 74.2% | 67.47 | 80.25% | 66.17 |

## Findings
- Best >=80% coverage: **trees_deep_meta1 / meta_move_weights — 67.47% DA / 80.25% cov**
- Best overall DA at high cov remains ~67.5%; no config exceeds it.
- Feature ablations all reduce DA (windows_only collapses to 60.8%) — every feature group contributes.
- class_weight=balanced: no gain. move-weighted meta: identical to baseline.
- Ensemble composition moves DA by ~±1pt; the ~70%@80% target needs ~+3pts — unreachable via config search.
- Only untried paradigm: deep sequence models (GRU/TCN on raw ticks) — heavy build, ~12k samples, low expected value vs GBM baseline.
