# V17 Evidence Audit

Ledger: `test_data\reports\ONE_SECOND_TARGETED_CAUSAL_V17_LEDGER.csv` — recomputed from committed predictions; no retraining.

## Selective operating point
- Conditional DA: **66.13%** (1111/1680 directional)
- Coverage: **85.45%** (2514/2942 eligible decisions)
- 95% CI (block bootstrap over 60 trading dates): **[63.84%, 68.45%]**
- Baselines: majority-class 53.48%, random 50.00%
- Full-coverage (unfiltered) DA: 66.00%

## Execution simulation (NOT live-fill validation)
- Trades: 2514, gross P&L 13,400,000 VND, net P&L -162,580,000 VND (cost/trade 70,000 VND)
- Max drawdown 162,490,000 VND, profit factor 0.004409063074097012

## Monthly breakdown
| month | covered | directional | DA % |
|-------|---------|-------------|------|
| 2026-09 | 844 | 566 | 63.074204946996474 |
| 2026-10 | 908 | 599 | 67.4457429048414 |
| 2026-11 | 762 | 515 | 67.96116504854369 |
