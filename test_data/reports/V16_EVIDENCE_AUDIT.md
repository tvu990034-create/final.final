# V16 Evidence Audit

Ledger: `test_data\reports\ONE_SECOND_TARGETED_CAUSAL_V16_LEDGER.csv` — recomputed from committed predictions; no retraining.

## Selective operating point
- Conditional DA: **66.19%** (1065/1609 directional)
- Coverage: **81.27%** (2391/2942 eligible decisions)
- 95% CI (block bootstrap over 60 trading dates): **[63.84%, 68.61%]**
- Baselines: majority-class 53.48%, random 50.00%
- Full-coverage (unfiltered) DA: 65.70%

## Execution simulation (NOT live-fill validation)
- Trades: 2391, gross P&L 13,040,000 VND, net P&L -154,330,000 VND (cost/trade 70,000 VND)
- Max drawdown 154,240,000 VND, profit factor 0.004836213567191402

## Monthly breakdown
| month | covered | directional | DA % |
|-------|---------|-------------|------|
| 2026-09 | 809 | 545 | 63.30275229357798 |
| 2026-10 | 854 | 566 | 68.02120141342756 |
| 2026-11 | 728 | 498 | 67.26907630522089 |
