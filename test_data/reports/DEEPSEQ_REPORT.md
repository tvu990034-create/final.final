# Deep Sequence Model Experiment (GRU)

Last untried paradigm for the 70%-DA-at-80%-coverage target.

## Setup

- `scripts/build_seq_cache.py`: last 128 ticks per matched decision,
  features [ret_bps, log1p(vol), side, log1p(dt_ms)] — strictly causal
  (ticks before decision_time), alignment verified 0 mismatches.
- `scripts/train_deepseq.py`: 2-layer GRU (hid=64, dropout 0.2),
  BCE loss, AdamW, early stop on validation loss, channel stats on
  train rows only. Same chronological splits + 10s embargo.

## Result

| Split | Standalone DA |
|-------|---------------|
| Validation | 56.01% (n=1,173 dir) |
| Test | **54.19%** (n=1,694 dir) |

vs tabular ensemble unfiltered DA ~66%. The GRU underperforms by ~12pts —
with ~7.7k training sequences it cannot extract what the engineered
window features already encode. Predictions saved to
`DEEPSEQ_PREDS.csv`; not integrated into the ensemble (no plausible
mechanism for a 54% signal to improve a 66% ensemble).

## Conclusion

Every paradigm now tested: tabular GBM ensembles, microstructure
features, expected-value regression, 22 model configs, feature
ablations, and deep sequence modeling. The frontier stands:
**~70% DA at ~56% coverage / ~67.5% DA at ~80% coverage.** The joint
target is infeasible on this dataset.
