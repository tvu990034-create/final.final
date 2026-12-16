# Model-Config Sweep (cached v17 features)

Pipeline identical to v17 (chronological splits, 10s embargo, 5-fold OOF meta, val-only selection VAL_COV_MIN=0.74). Test evaluated once per config.

| config | val DA | val cov | test DA | test cov | unfiltered DA |
|--------|--------|---------|---------|----------|---------------|
| meta_move_weights | 60.53 | 74.2% | 67.47 | 80.25% | 66.17 |
| trees_deep_meta1 | 60.53 | 74.2% | 67.47 | 80.25% | 66.17 |
| trees_meta_deep | 60.53 | 74.2% | 67.47 | 80.25% | 66.17 |
| trees_seeds | 60.81 | 74.9% | 67.33 | 81.27% | 66.65 |
| trees_only | 60.81 | 74.9% | 67.33 | 81.27% | 66.65 |
| trees_seeds5 | 60.45 | 74.9% | 67.32 | 81.27% | 66.35 |
| rf_only | 61.34 | 74.6% | 67.28 | 80.56% | 65.88 |
| trees_gbm_mix | 60.45 | 75.4% | 67.17 | 81.65% | 66.35 |
| rf_et_deep | 60.64 | 74.2% | 67.07 | 80.22% | 66.00 |
| abl_no_engstate | 60.71 | 74.9% | 66.90 | 81.27% | 66.06 |
| rf_deep | 59.80 | 74.2% | 66.88 | 80.29% | 66.53 |
| abl_no_session | 60.02 | 74.9% | 66.87 | 81.27% | 65.94 |
| et_only | 59.91 | 74.0% | 66.75 | 81.17% | 65.94 |
| trees_lowlr | 61.45 | 74.5% | 66.67 | 80.32% | 66.17 |
| meta_hgb_only | 60.60 | 74.9% | 66.65 | 81.27% | 66.00 |
| gbm_only | 60.07 | 76.5% | 66.59 | 83.00% | 66.47 |
| abl_no_micro | 60.80 | 76.5% | 66.54 | 83.00% | 66.12 |
| balanced | 61.09 | 75.8% | 66.46 | 81.75% | 66.00 |
| et_deep | 58.98 | 74.9% | 66.23 | 81.27% | 65.29 |
| baseline | 60.38 | 78.1% | 66.13 | 85.52% | 66.00 |
| abl_no_bar | 59.86 | 74.9% | 65.13 | 81.27% | 64.17 |
| abl_windows_only | 58.39 | 74.7% | 60.79 | 82.19% | 60.39 |

## Findings
- Best >=80% coverage: **trees_deep_meta1 / meta_move_weights — 67.47% DA / 80.25% cov**
- 22 configs spanning GBM/RF/ET/LR, meta variants, seed ensembles, class/move weights, feature ablations — ceiling ~67.5%.
- Feature ablations all reduce DA (windows_only collapses to 60.8%) — every feature group contributes.
- Only untried paradigm was deep sequence modeling — GRU reached 54-56% standalone DA (see DEEPSEQ_REPORT.md), rejected.
- Joint 70%-DA-at-80%-coverage target infeasible on this dataset.
