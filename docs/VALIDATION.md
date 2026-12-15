# Validation Protocol

This document defines the chronological splits, embargo rules and selection
protocol used by the canonical 1-second directional-accuracy pipeline
(`scripts/run_1s_targeted_causal_v15.py`).

## Splits

| Period | Range | Role |
|--------|-------|------|
| Train | `< 2026-07-01` | Fit base models |
| Validation | `2026-07-01` → `2026-09-01` | Meta-model OOF training support, strategy/threshold selection |
| Test | `>= 2026-09-01` | Single evaluation after artifact freeze |
| Forward | `2026-11-27` session | `run_1s_frozen_forward.py` — post-artifact unseen check |

All splits are chronological. No random shuffling is used anywhere.

## Embargo and overlap control

- A **10-second embargo** is applied at every split boundary. The label
  window is ~3 s (1 s horizon + matching tolerance), so 10 s strictly
  exceeds the maximum label span and prevents any training row's outcome
  window from overlapping a validation/test decision time.
- Matched observations require an entry trade within
  `DEFAULT_DELAY_MS = 1000` ms after decision availability and an exit
  trade at/after entry + 1 s within `MAX_HOLDING_MS = 2000` ms.

## Out-of-fold meta-model

- The meta-model (P(correct)) is trained on **5-fold out-of-fold**
  predictions: each fold's base models predict only rows outside that
  fold, so meta-training labels never see in-sample base predictions.
- Scalers are fit **per fold on fold-train rows only** (fixed after the
  second audit; previously fit on all train data — a leakage defect).
- The final artifact is refit on train+validation after the operating
  point is frozen, then applied to test exactly once.

## Threshold freezing

- v15 selects `rcomb_0.650` (score = 0.5·meta_conf + 0.5·conf_dir,
  top-35% by rank) using **validation data only**: maximum coverage
  subject to validation DA ≥ 63.0%.
- `run_1s_frozen_forward.py` converts this to an **absolute threshold**
  `tau = 0.433732` computed on validation scores only. The forward
  evaluation never recomputes a quantile on the scored frame — this was
  the first audit's critical finding and is now regression-tested in
  `tests/test_frozen_forward.py`.

## Coverage accounting

- Coverage denominator = **all predeclared eligible engine-signal
  decisions**, including unmatched/uncovered ones. Uncovered decisions
  are reported, never dropped from the denominator.
- FLAT outcomes count as incorrect and remain in denominators.
- Abstentions (`final_prediction = 0`) are counted explicitly.

## Known limitations

- The test window (2026-09-01 → 2026-11-26) was reused across variants
  v8–v15; each run's internal selection was validation-only, but
  cross-version selection is mild experimenter bias.
- n ≈ 1,174 directional covered decisions → 95% CI ≈ ±2.5 pt
  (see `V15_EVIDENCE_AUDIT.md` for the date-cluster bootstrap interval).
- Directional accuracy is measured on trade prices; it is not executable
  fill accuracy and does not model spread, queue priority, fees or
  market impact (see the execution simulation section of the evidence
  audit for a first-order cost sensitivity).
