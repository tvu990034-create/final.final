# v15 Evidence Audit

Ledger: `test_data\reports\ONE_SECOND_TARGETED_CAUSAL_V15_LEDGER.csv` — recomputed from committed predictions; no retraining.

## Selective operating point
- Conditional DA: **70.02%** (822/1174 directional)
- Coverage: **56.19%** (1653/2942 eligible decisions)
- 95% CI (block bootstrap over 60 trading dates): **[67.60%, 72.51%]**
- Baselines: majority-class 53.48%, random 50.00%
- Full-coverage (unfiltered) DA: 65.70%

## Execution simulation (NOT live-fill validation)
- Trades: 1653, gross P&L 11,890,000 VND, net P&L -103,820,000 VND (cost/trade 70,000 VND)
- Max drawdown 103,730,000 VND, profit factor 0.007077276205050174

## Monthly breakdown
| month | covered | directional | DA % |
|-------|---------|-------------|------|
| 2026-09 | 559 | 397 | 66.49874055415617 |
| 2026-10 | 583 | 413 | 72.39709443099274 |
| 2026-11 | 511 | 364 | 71.15384615384616 |
