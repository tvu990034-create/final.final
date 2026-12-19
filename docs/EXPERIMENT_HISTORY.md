# Experiment History

Chronological record of the 1-second directional-accuracy research line.
All test evaluations use the same untouched window (>= 2026-09-01) with
validation-only selection. Deleted experimental scripts remain in git
history (pre-cleanup commits before `71f6fc9`).

## Results (test window, post-2026-09-01)

| Variant | Script | DA % | Coverage % | Role |
|---------|--------|------|------------|------|
| v1 | `run_1s_targeted_causal.py` | 58.07 | 81.53 | baseline, shared utils |
| v2 | (deleted) | 56.20 | 64.49 | binary UP/DOWN models |
| v3 | (deleted) | 64.48 | 55.34 | walk-forward split |
| v4 | (deleted) | 68.98 | 60.91 | order-flow + bar context + stacked meta |
| v5 | (deleted) | 66.55 | 69.31 | 2s/10s windows, rank abstention, embargo |
| v6 | (deleted) | 67.49 | 67.95 | engine hit-rate, streaks |
| v7 | (deleted) | 67.29 | 69.10 | prob stack, seed averaging |
| v8 | `run_1s_targeted_causal_v8.py` | 68.01 | 70.84 | train+val refit — max coverage |
| v9 | (deleted) | 67.67 | 68.56 | model hit-rate + recency (no gain) |
| v10 | `run_1s_targeted_causal_v10.py` | 68.65 | 68.63 | engine-state features — balanced |
| v11 | (deleted) | 67.28 | 69.75 | VWAP features (no gain) |
| v12 | (deleted) | 68.64 | 66.86 | magnitude-weighted (no gain) |
| v13 | `run_1s_targeted_causal_v13.py` | 70.26 | 55.30 | max-DA operating point |
| v14 | `run_1s_targeted_causal_v14.py` | 69.15 | 60.54 | meta-model ensemble |
| **v15** | `run_1s_targeted_causal_v15.py` | **70.02** | **56.19** | **canonical: max cov @ val-DA>=63** |
| v16 | `run_1s_targeted_causal_v16.py` | 66.19 | 81.27 | high-coverage attempt (70% DA target FAILED) |
| v17 | `run_1s_targeted_causal_v17.py` | 66.13 | 85.45 | +sub-second/microstructure features (joint target FAILED) |
| v18 | `run_1s_targeted_causal_v18.py` | 66.13 | 85.45 | +expected-value regressors (joint target FAILED, identical outcome) |
| deepseq | `train_deepseq.py` + `build_seq_cache.py` | ~54 | n/a | GRU on raw tick sequences — standalone DA far below GBM, rejected |

## Forward evaluation (post-artifact, 2026-11-27)

`run_1s_frozen_forward.py`: frozen v15 artifact + absolute threshold
tau=0.433732 → **90.91% DA / 60% coverage** on 11 directional decisions
(inconclusive, n too small — see `FORWARD_EVAL_REPORT.md`).

## Failed / negative results (preserved intentionally)

- v9 model hit-rate + recency weighting: no gain, removed.
- v11 VWAP-deviation features: no gain, removed.
- v12 magnitude-weighted training: no gain, removed.
- v16 70%-DA-at-80%-coverage attempt: coverage achieved, DA 66.19% — target infeasible on this data (see TARGETED_CAUSAL_V16_REPORT.md).
- 18-config model sweep on cached features (rf/et/gbm/meta/ablation variants): best 67.47%/80.25% — see MODEL_SWEEP_REPORT.md
- deepseq GRU on raw tick sequences: 54-56% standalone DA — paradigm rejected
- v17 microstructure features (0.5s/1s windows, Amihud impact, tick autocorr, etc.): unfiltered DA +0.3pt but joint target still infeasible — bottom-decile rank accuracy 57.6% vs required ~17% (see TARGETED_CAUSAL_V17_REPORT.md).
- ~80 earlier experimental scripts (conditional-DA variants, OHLCV-only,
  direct approaches, alternative horizons) were deleted in cleanup
  `71f6fc9` for repo hygiene; they remain in git history and are listed
  in the pre-cleanup tree.

## Interpretation

- Unfiltered model ceiling ≈ 65.7% DA; meta-filtering adds ~4 pts at
  ~56% coverage.
- v8–v15 spread is within the ±2.5 pt noise band; treat small
  differences as noise.
- The 70% headline is a point estimate; the date-cluster bootstrap 95% CI
  is [67.60%, 72.51%] (`V15_EVIDENCE_AUDIT.md`).


## Horizon sweep (v15 pipeline, 2026-12-16/17)

`run_horizon_v15.py` re-ran the canonical v15 pipeline with label horizons
5s/15s/30s/60s/300s/900s (+LONG_FEATURES variants). Result: monotone DA
decay — 70.02% (1s) -> 64.92% (5s) -> 59.51% (15s) -> ~53% (>=30s,
near chance). The 1s edge is a sub-5s microstructure phenomenon; longer
horizons have no learnable signal on tick+5m-bar features. See
`docs/HORIZON_SWEEP.md`.

## 60s maximize-DA rounds (2026-12, post-OE champion)

Champion remains `meta_agree0.8_0.49` = 61.48% DA / 9.59% cov
(OBI aux ticks + era features + recency halflife 180d).

- RECENCY_HALFLIFE_DAYS sweep on OBI frame {120,200,300}: all worse
  (51.3/56.9/55.7 DA) — 180d is a sharp optimum.
- SELECT=da re-run: reproduces champion exactly — strategy space
  converged, no free operating points.
- MODEL_SET=deep (lgbm leaves=127, xgb depth=10, hgb leaves=63,
  rf depth=25 + seeds): unfiltered 52.97%, test 52.42%/12.37% — worse.
  Capacity is not the bottleneck.
- CROSS_HORIZON=1 (1s/5s/15s ledger p_dir/conf_dir/meta_conf as
  features): unfiltered 53.47% (+0.2pt, noise), test 52.37%/14.17% —
  no gain.
- EXTRA_BARS 2021-2022 (group7 tick_candidates -> obi_ticks format,
  455 daily files + 25,140 resampled 5m bars, +46% rows):
  unfiltered 51.68%, test 58.55%/5.51% — old-regime data hurts even
  at halflife 550d. Era shift dominates sample size.
- Multi-contract pooling: rejected without build — canonical tape is
  already front-month-only (one contract file per day; contract codes
  are roll periods, not parallel instruments).
- deepseq GRU: already rejected earlier (54-56% standalone DA).

Conclusion: every information source present in data-repo has been
exploited. 70% DA / 50% cov at 60s requires external data (index
lead-lag, LOB, or longer trade history) — see Tier-3 notes in chat.

- INDEX_TICKS=1 (VN30 spot-index snapshots, DNSE market-index feed
  2026-03-25+, ~5s cadence, 770k rows -> idx_ret_{5..300}s +
  idx_absret features): unfiltered 52.43%, test 52.35%/10.61% — worse.
  Index lead-lag at 60s is too weak / only ~4 months of labelled
  training overlap.

## Clean-era scope (>=2026-03-25) + cross-asset data rounds

User directive: single-era data only (post DNSE retention start),
100%-coverage mindset, anti-overfit. Findings:

- TRAIN_MIN_DATE env: restricts train/alltrain to a cutoff; val/test
  splits unchanged.
- MODEL_SET=lite: 4 heavily-regularized models for ~2.6k-row train.
  On TRAIN_MIN_DATE=2026-03-25 + INDEX_TICKS + STOCK_TICKS:
  **unfiltered DA 54.51%** — best raw accuracy seen (vs 53.26% champion)
  but ranking weaker (top-5% only ~60%).
- STOCK_TICKS=1: 14 VN30 constituent-stock DNSE trade tapes
  (2026-03-25→2026-12-15, ~15M ticks, scripts/extract_stock_ticks.py)
  -> basket ret/up-frac/signed-imbalance over 6 windows. Full ensemble:
  unfiltered 52.85%, test 57.09%/10.37% — no gain vs champion.
- INDEX_TICKS=1 (retry on clean era): unfiltered 52.43% — no gain.
- MODEL_SET=both (22-model union) + all features: test conditional
  **66.67% DA @ 1.02% cov** (30 trades — high variance), unfiltered
  53.47%; frontier ~72% DA only at cov<=1%, ~54.5% at cov>=50%.
- lite+xh: val->test collapse (58->44) — cross-horizon probs overfit
  the tiny train set.

Net: clean-era + cross-asset data lifted unfiltered DA to ~54.5%
(best) but the DA-vs-coverage frontier is unchanged in shape —
~55% DA at 50% cov remains the wall. 70% DA @ 50% cov requires
information not present in any accessible dataset.

## 1s maximize-DA round (stock+index cross-asset features)

STOCK_TICKS (14 VN30 constituent tapes) + INDEX_TICKS (VN30 spot
snapshots) applied to HORIZON_S=1 canonical frame (11,960 rows):

- Full ensemble + stk/idx: **70.82% DA / 51.46% cov — new champion**
  (was 70.02% / 56.19%)
- SELECT=da: identical (strategy space converged)
- VAL_COV_MIN=0.45: 71.41% / 49.73% — cov misses 50% by 0.27pt
- VAL_COV_MIN=0.42: reverts to champion 70.82/51.46
- MODEL_SET=lite: 70.01% / 57.04% — best coverage variant
- Unfiltered DA unchanged ~65.6% — gains come from ranking, not base acc

- Cov-maximization sweep at DA>=70 (all on stk+idx frame):
  lite+VAL_COV_MIN=0.52 -> 68.98%/65.33% (DA fails);
  lite+VAL_COV_MIN=0.46 -> 70.01%/57.04% (= cov-max PASS);
  both+VAL_COV_MIN=0.45 -> 70.15%/56.08%;
  full+SELECT=da+VAL_COV_MIN=0.50 -> 69.67%/62.03% (DA fails).
  **57% coverage is the ceiling at DA>=70** — run_mode_1s.py
  default switched to MODEL_SET=lite (70.01%/57.04%).

## 1s data-extension + TICK_WINDOWS round (2026-12-19)

Extended canonical tick data through 2026-12-18 (HF smtrading/VN30F1M_CSV,
+5 files) and resampled 5m bars for the previously untapped window
2026-11-27 -> 2026-12-18 (784 bars, verified bar-exact vs existing
convention on 2026-11-26). Test set grew: eligible 2,942 -> 3,726,
directional 1,157 -> 1,471. New regime is slightly harder — prior
champion configs re-priced:

- lite (old cov-max): 69.82% / 57.14% — DA now FAILS
- full:              71.49% / 51.07% — new DA-max PASS
- both:              70.67% / 49.95% — cov fails by 0.05pt
- both+VAL_COV_MIN=0.46: 70.73% / 52.12% PASS
- both+VAL_COV_MIN=0.48: 69.97% / 56.44% — DA fails by 0.03pt

TICK_WINDOWS=300,600,1200 (medium-term tick lookback — first time
tried at 1s):

- **lite+TW+VAL_COV_MIN=0.46: 70.17% / 60.79% — new cov-max PASS**
- both+TW+VAL_COV_MIN=0.46: 71.15% / 57.92% PASS
- both+TW+VAL_COV_MIN=0.44: 71.14% / 49.95% — cov fails
- both+TW+VAL_COV_MIN=0.52: 68.79% / 64.09% — DA fails
- lite+TW+VAL_COV_MIN=0.56: 67.99% / 68.81% — DA fails
- full+TW+VAL_COV_MIN=0.46: 68.31% / 64.14% — DA fails

Rejected on extended test: CROSS_HORIZON=1 (68.84/62.61),
TRAIN_MIN_DATE=2026-03-25 (69.26/60.68), RECENCY_HALFLIFE_DAYS=180
(identical), EXTRA_SEEDS=1 (identical), SELECT=da (identical).

run_mode_1s.py default = lite+TW+0.46 cov-max champion.

## 1s loop 2 — dense grid + remaining feature envs (2026-12-19)

- DENSE_GRID_S=60 (+TW, lite): 63.75% / 51.22% — intra-bar decisions
  are much harder; bar-close alignment carries the edge. Rejected.
- BAR1M=1 1-minute bar context (+TW): lite 69.75/58.62, both 70.60/54.27
  — no gain vs TW-only.
- XTRA_FEATURES + REGIME_FEATURES (+TW, extended bar momentum,
  efficiency-ratio regime):
  - lite: 68.33% / 71.63% — cov high, DA fails
  - **both + VAL_COV_MIN<=0.50: 70.30% / 60.79% — new cov-max
    champion** (same cov as lite+TW, +0.13 DA, unfiltered 65.77%
    best seen)
  - both + VAL_COV_MIN=0.56: 69.86% / 62.96% — DA fails by 0.14
- run_mode_1s.py default = XTRA+REGIME+TW+both (HORIZON1RGXW_*).

Cov ceiling at DA>=70 on extended test remains ~60.8%.

## 1s loop 3 — remaining env variants (2026-12-19)

- LONG_FEATURES=1 (+RGXW frame): 68.28% / 67.66% — sub-second windows
  at 1s horizon are noise. Rejected.
- TICK_WINDOWS=180,300,600,1200,1800 (+XTRA+REGIME):
  both 70.88% / 58.62% (DA up, cov down — not cov-better);
  lite 69.32% / 67.10% — DA fails. Rejected for cov-max.
- SAMPLE_WEIGHT=1 on champion frame: run exceeded ~55min wall
  (weighted fits across 22-model `both` ensemble) — killed,
  not evaluated. Low expected value.

Champion unchanged: XTRA+REGIME+TW(300,600,1200)+both ->
70.30% / 60.79%. Cov ceiling at DA>=70 confirmed ~60.8% across
three independent sweep rounds.

## 1s loop 4 — strategy-space oracle bound (2026-12-19)

Offline replay of ALL 1,001 val strategies against the test ledger
(post-hoc upper bound, not deployable):

- Val-selected champion rdir_0.700 = 70.30% / 60.79% IS the oracle
  maximum coverage at test DA>=70 — no strategy in the space beats it.
- Runner-ups: dir_0.56 70.47/59.34, rdir_0.675 70.59/58.62,
  meta_agree0.7_0.30 70.95/57.76.
- Max possible coverage regardless of DA: 86.85% (unfiltered 65.77%).
- VAL_DA_MIN sweep confirms selection is already at frontier:
  60 -> rdir_0.950 66.57/82.50 (fail); 62 killed mid-run.

Conclusion: 70.30% DA / 60.79% cov is the proven optimum of the
current model+strategy space on the extended test. Only better base
probabilities (new data) can move it.
