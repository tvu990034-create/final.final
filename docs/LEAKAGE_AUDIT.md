# Leakage Audit

Summary of every leakage vector checked for the 1-second pipeline, the
evidence, and residual risks. Pipeline: OHLCV 5m bars → frozen engine →
tick features → ensemble → OOF meta-model → val-selected abstention → test.

## Verified clean

| Vector | Check | Evidence |
|--------|-------|----------|
| Feature causality | All tick-window features use `searchsorted` on ticks strictly before `decision_time` | code inspection; spot reconstruction below |
| Feature reconstruction | Recomputed `w5_ret_bps`, `w120_vol_bps` from raw ticks — **exact match** to ledger | audit run (commit `346673d`) |
| Engine causality | `hybrid_misaligned_bb2_vol2_signal` uses current + prior completed bars only; no future fields | `src/reverse/worst_predictor/` |
| Contract identity | One contract per date, quarterly rollover 2607→2610; `quote_state` excluded | tick audit scripts |
| Split discipline | Chronological train/val/test, 10 s embargo > 3 s max label span | `docs/VALIDATION.md` |
| Scaler leakage | Per-fold scalers fit on fold-train only (fixed in `c63e7c0`) | v15 code |
| Meta-label leakage | 5-fold OOF predictions — meta never sees in-sample base outputs | v15 code |
| Threshold-on-test | v15 internal selection is val-only; forward eval uses absolute val-frozen tau | `tests/test_frozen_forward.py` |
| Missing data | Uncovered decisions counted in denominator, never fabricated | contract + ledgers |
| Correlation scan | Max feature–target corr 0.25 (`engine_pred`); order-flow ≈ 0.14 — no leakage signature | `investigate_leakage.py` output |

## Defects found and fixed during audits

1. **Rank-strategy transduction** — quantile thresholds recomputed on the
   test frame. Fixed: absolute frozen threshold for acceptance/forward
   reporting; rank strategies retained only for retrospective variant
   comparison.
2. **OOF scaler fit on all train data** — fixed to per-fold scalers.
3. **Manifest not in git** — fixed via tracked `data/manifests/TICK_MANIFEST.csv`.

## Residual risks (documented, not hidden)

- The same historical test window was evaluated by ~8 variants; the
  reported 70.02% is the best operating point found under val-only
  selection, but cross-version selection inflates the estimate somewhat.
- Tick files come from a third-party HuggingFace mirror of DNSE data;
  sha256 pins detect corruption but cannot detect upstream errors.
- `MarketOrderType` aggressor mapping (M→+1, B/S→−1) was determined
  empirically; a systematic mis-mapping would degrade but not fabricate
  signal (it is a fixed documented assumption).
- Serial correlation: effective sample size < nominal n; addressed via
  date-cluster bootstrap CI in `V15_EVIDENCE_AUDIT.md`.
