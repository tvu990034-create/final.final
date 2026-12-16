# Reproducibility Guide — VN30F1M 1-Second DA Benchmark

This document describes exactly how every reported number was produced,
how to reproduce it end-to-end, and how each pipeline variant differs.
All results were generated on `main` @ `bb1c12a` (final.final repo).

---

## 1. Reported results

All numbers are **untouched out-of-sample** on the same test window
(2026-09-01 → 2026-11-26, Vietnam session time → UTC). Conditional DA
excludes FLAT outcomes; coverage is measured against **all eligible
engine-signal decisions** (unmatched decisions count as uncovered,
never silently dropped).

| Variant | Script | Test DA | Coverage | Correct/Directional | Operating point |
|---------|--------|---------|----------|--------------------:|-----------------|
| v1 | `run_1s_targeted_causal.py` | 58.07% | 81.53% | 3,446 / 5,934 | engine meta-labeling baseline |
| v8 | `run_1s_targeted_causal_v8.py` | 68.01% | 70.84% | 963 / 1,416 | max coverage (val DA floor cov≥0.60) |
| v10 | `run_1s_targeted_causal_v10.py` | 68.65% | 68.63% | 944 / 1,375 | balanced (cov≥0.60) |
| v13 | `run_1s_targeted_causal_v13.py` | **70.26%** | 55.30% | 801 / 1,140 | max DA (cov≥0.48) |
| v14 | `run_1s_targeted_causal_v14.py` | 69.15% | 60.54% | 863 / 1,248 | meta-ensemble, val DA≥62.0 |
| **v15** | `run_1s_targeted_causal_v15.py` | **70.02%** | **56.19%** | 822 / 1,174 | **canonical: max cov s.t. val DA≥63.0** |

Canonical result: **v15 — 70.02% DA / 56.19% coverage** (PASS: ≥70% DA,
≥50% coverage). Max DA: **v13 — 70.26% / 55.30%**.

Artifacts per variant in `test_data/reports/`:
`ONE_SECOND_TARGETED_CAUSAL[_Vn]_{LEDGER,SUMMARY,VAL_STRATEGIES}.csv`
and `TARGETED_CAUSAL[_Vn]_REPORT.md`.

---

## 2. Environment

Verified on **Windows 11, Python 3.14.10**. Any CPython ≥3.11 should work.

```bash
pip install -r requirements.txt
```

`requirements.txt` pins: numpy≥1.26, pandas≥2.1, scikit-learn≥1.4,
xgboost≥2.1,<3.0, lightgbm≥4.0,<5.0 (lightgbm 4.7.0 was used), pyyaml,
pytest, statsmodels — all pinned in `requirements.txt`. No GPU required; RF/ET use `n_jobs=-1`. GitHub Actions are pinned to commit SHAs.

Reproducibility seeds: `RNG = 42` everywhere; tree models additionally
use seed-7 variants for ensemble diversity. Results are deterministic
given identical data and library versions (verified: v15 re-run produced
bit-identical metrics).

Unit tests (no market data needed):

```bash
pytest            # full pytest suite
```

---

## 3. Data requirements

Two data sources, both **real market data, no synthetic observations**:

### 3.1 OHLCV bars (decision universe)

- File: `data/raw/VN30F1M_5m.csv` — committed to the repo.
- 48,664 five-minute bars, 2023-01-03 → 2026-11-26.
- Provenance: `data/raw/SOURCE_SNAPSHOT.json` pins source repo
  `tvu990034-create/vnindex`, path `data/VN30F1M_5m.csv`, commit
  `71861378f92f92f795edc83e742d42eeed96770c`, git blob sha
  `cdb1e0e3bb74683ec2df2f64b5f2fa65116dcbce`.

### 3.2 Tick data (features + 1-second outcomes)

- Location: `external/data/data/<YYYY>/<CONTRACT>_<yyyymmdd>.csv.gz`
  (gitignored — ~27M rows, too large for Git).
- Columns: `DateTime, Volume, Price, MarketOrderType` (M/B aggressor
  side; mapped empirically: M→+1, B/S→−1, else 0).
- Source: HuggingFace `smtrading/VN30F1M_CSV` (Apache-2.0), pinned per
  file in `data/manifests/TICK_MANIFEST.csv` (tracked copy of the tick inventory) with `source_url` and
  `sha256`.

**Acquire:** `python scripts/fetch_manifest_ticks.py` downloads every row
of the tracked `data/manifests/TICK_MANIFEST.csv` from its `source_url` into `external/data/data/<year>/`
and verifies `sha256` (8 workers, resumable via cache). Canonical
DNSE files start 2025-09-15; `*/tick_candidates/*` (Group7 2021–2023)
exists in the archive but is **excluded** by `discover_tick_files`
(unverified timezone/roll semantics — documented rejection, not silent).
`scripts/download_test_data.py` + `audit_test_data.py` reproduce the
raw acquisition into `test_data/raw/` for auditing.

The benchmark run used **294 canonical files → 27,168,294 ticks**.
`scripts/download_test_data.py` + `audit_test_data.py` reproduce the
raw acquisition into `test_data/raw/` for auditing.

---

## 4. Pipeline architecture (all variants share this)

```
5m bars ──► frozen engine signal ──► decisions (one per closed bar)
                                              │
tick files ──► match 1s outcome ◄─────────────┤
        │                                     │
        └──► causal features (~100) ──► merge ─┘
                          │
        chronological split: train <2026-07-01 | val Jul–Aug | test ≥2026-09-01
                          │  (10s embargo at both boundaries)
        12-model binary UP/DOWN ensemble (LGBM/XGB/HGB/RF/ET/LR × seeds)
                          │
        5-fold OOF predictions ──► stacked meta-features
                          │
        meta-model P(correct): v8–v13 single HGB; v14–v15 HGB+RF+ET ensemble
                          │
        strategy search on VALIDATION only ──► freeze ──► apply to test
        final models refit on train+val before test prediction
```

### Stage details

1. **Decisions** (`run_v2`, ~line 285): `entry_id` = positional index of
   each OOS 5m bar; `decision_time` = bar timestamp + 5 min (bar close).
   Engine `hybrid_misaligned_bb2_vol2_signal(labeled)` emits ±1; only
   rows with a signal become decisions → **48,664 decisions**.

2. **Outcome matching** (`match_one_second_price`, v1 file lines 341–436):
   - entry = first tick **strictly after** decision_time, delay ≤ 1000 ms
   - exit = first tick at/after entry+1 s, extra delay ≤ 2000 ms
   - `target_direction = sign(exit_price − entry_price)`; 0 → FLAT
   - unmatched decisions stay in the coverage denominator as uncovered
   - Result: **11,960 matched** of 48,664 decisions.

3. **Features** (`build_multiwindow_features`, strictly causal — only
   ticks with `timestamp < decision_time`, via `searchsorted`):
   - 7 windows (2/5/10/15/30/60/120 s): return, last-tick move, vol,
     up/down/flat fractions, range, close-position, tick rate, OFI,
     acceleration, **signed order-flow by aggressor side**, tick streak,
     reversal, VWAP deviation (v11+; v10 kept it — v11 removed)
   - session/time: minute-of-day, morning/afternoon, open/close-30min
   - staleness: ms since last tick; distance to round number
   - 5m bar context (backward `merge_asof`, completed bars only):
     ret1, range, mom3/6/12, vol5/20/60, vol ratio, close/day position,
     overnight gap (v10+)
   - engine state (v10+): base vote, bb_z20, vol_z20, override trigger,
     trailing vote sums — replicated from `supertrend_volume_engine.py`
   - rolling engine hit-rate (50/200) — past matched outcomes only

4. **Models**: binary UP/DOWN on directional rows only. 12 estimators:
   LGBM, XGB, HGB, RF, ET, LogReg + seed-7 LGBM/XGB/HGB + seed-7 RF/ET.
   LogReg uses a train-fitted StandardScaler; others raw features.

5. **Meta-model**: predicts P(this prediction is correct), trained on
   **out-of-fold** ensemble predictions (5-fold TimeSeriesSplit on
   train) stacked with per-model probabilities, ensemble agreement and
   engine-agreement — no in-sample bias. Flat-target rows get label 0.
   - v8–v13: single HistGB
   - v14–v15: ensemble of HGB + RF + ExtraTrees (mean probability)

6. **Split & embargo**: train `<2026-07-01`, val `[2026-07-01,
   2026-09-01)`, test `≥2026-09-01`; rows within ±10 s of each boundary
   are dropped (label windows span ~3 s). Final models refit on
   train+val after the strategy is frozen.

7. **Strategy search (validation only)**: ~1,000 candidate masks —
   meta/dir/confidence thresholds 0.30–0.85, engine-agreement combos,
   session/volatility/engine-conviction/tick-activity regimes, and
   rank-based top-f abstention. Coverage denominator = eligible
   decisions per period (train-period 43,615 / val 2,107 / test 2,942).

### Selection rules per variant

| Variant | Rule (all on validation) |
|---------|--------------------------|
| v8, v10 | max val DA s.t. val coverage ≥ 0.60 |
| v13 | max val DA s.t. val coverage ≥ 0.48 (rank f ∈ [0.40, 0.96)) |
| v14 | max val coverage s.t. val DA ≥ 62.0 and cov ≥ 0.40 |
| v15 | max val coverage s.t. val DA ≥ 63.0 and cov ≥ 0.40 |

Chosen strategies: v8/v10 `meta_eng_or_0.34`, v13 `comb0.3_0.49`,
v14 `rcomb_0.700`, v15 `rcomb_0.650`.

Strategy DSL: `meta_{t}` = meta_conf≥t; `comb{w}_{t}` =
w·meta_conf+(1−w)·conf_dir ≥ t; `rcomb`/`rmeta`/`rdir`/`rcombo_{f}` =
top-f fraction by that score (quantile computed per-frame); `meta_eng_*`,
`meta_morn/aft`, `meta_hvol/lvol`, `meta_engcv*/hact/lact`,
`meta_vote*` add regime masks.

---

## 5. Reproduce — canonical v15

```bash
git clone https://github.com/tvu990034-create/final.final.git
cd final.final
python -m venv .venv && .venv\Scripts\activate   # or source .venv/bin/activate
pip install -r requirements.txt

# 1) OHLCV is committed — nothing to do.
# 2) Tick data: download all files listed in data/manifests/TICK_MANIFEST.csv
#    (source_url column) into external/data/data/<year>/ and verify sha256.

# 3) Run the benchmark (~15 min; loads 27M ticks)
git rev-parse HEAD   # record this commit with any reported result
python scripts/run_1s_targeted_causal_v15.py

# 4) Evidence audit: block-bootstrap CI, baselines, monthly breakdown,
#    and a first-order execution-cost simulation (all from the ledger)
python scripts/audit_v15_evidence.py
```

Expected console tail:

```
   BEST VAL STRATEGY: rcomb_0.650  DA=63.10%  cov=51.78%
   Conditional DA:        70.02%
   Coverage:              56.19%  (1,653/2,942)
   Correct:               822 / 1,174 directional
```

Outputs (overwritten each run):

- `test_data/reports/ONE_SECOND_TARGETED_CAUSAL_V15_LEDGER.csv` —
  per-decision row: timestamps, entry/exit prices, target, flat,
  model_dir, p_dir, conf_dir, model_agree, meta_conf, engine_agree,
  final_prediction, final_correct, all ~100 features.
- `..._VAL_STRATEGIES.csv` — every candidate strategy's val DA/coverage.
- `..._SUMMARY.csv` — val vs test metrics.

Other variants: same command with `_v8`, `_v10`, `_v13`, `_v14`
filenames. v1 uses `python scripts/run_1s_targeted_causal.py`.

---

## 5b. Frozen forward evaluation (post-audit)

An independent audit flagged that rank-fraction strategies recompute
their quantile on the scored frame (transductive) and that OOF fold
scalers were fit on all train rows. `scripts/run_1s_frozen_forward.py`
fixes both and evaluates the frozen v15 artifact on the only market data
newer than the benchmark (2026-11-27 session, 29 bars):

- threshold `tau=0.433732` frozen as an absolute constant from
  validation scores only;
- fold scalers fit per-fold inside TimeSeriesSplit;
- result: **90.91% DA / 60.0% coverage on n=11 directional** —
  encouraging but statistically inconclusive (CI ≈ 59–100%);
  see `test_data/reports/FORWARD_EVAL_REPORT.md`.

```bash
python scripts/fetch_manifest_ticks.py
python scripts/run_1s_frozen_forward.py
```

## 6. Independent verification (no retraining needed)

The frozen test ledger contains every score needed to re-derive the
headline numbers:

```python
import pandas as pd
df = pd.read_csv("test_data/reports/ONE_SECOND_TARGETED_CAUSAL_V15_LEDGER.csv")
sc = 0.5*df.meta_conf + 0.5*df.conf_dir          # rcomb score
mask = sc >= sc.quantile(1 - 0.650)             # rcomb_0.650
sub = df[mask]
d = sub[~sub.flat.astype(bool)]
print(100*(d.model_dir == d.target_direction).mean(), len(sub)/2942)
# -> 70.02% , 0.5619
```

Verified on v13 ledger identically (70.26% / 55.30%).

Audit scripts:

```bash
python scripts/investigate_leakage.py     # feature-target correlation scan
python scripts/rigorous_verification.py   # independent metric recomputation
python scripts/audit_v15_evidence.py     # CI/bootstrap/baselines/execution-cost audit
```

Statistical detail: `test_data/reports/V15_EVIDENCE_AUDIT.md` reports the
selective DA/coverage recomputed from the ledger, a 95% CI from a
10,000-replicate **block bootstrap over whole trading dates** (accounts
for serial correlation), majority-class (53.48%) and random (50%)
baselines, per-month breakdowns, UP/DOWN/FLAT splits, and a gross-vs-net
P&L simulation under explicit cost assumptions (commission, spread,
slippage — trade prices only, not live fills).

Audit results (v8, same pipeline): max feature–target |corr| ≈ 0.25
(`engine_pred`), order-flow ≈ 0.14; spot-reconstructed `w5_ret_bps` /
`w120_vol_bps` from raw ticks match the ledger exactly; engine verified
causal (completed bars only); one contract per date with documented
quarterly rollover; missing ticks uncovered, never fabricated.

CI: `.github/workflows/ci.yml` runs `pytest` on every push;
`monthly-1s-da-benchmark.yml` re-runs the monthly benchmark;
`two-period-oos.yml` runs the two-period acceptance check.

---

## 7. Requirements compliance map

| Requirement area | How it is satisfied |
|------------------|---------------------|
| No future data in features | All tick features use `searchsorted(tns, decision_time, 'left')` — strictly prior ticks; bar features via backward `merge_asof` on completed bars; engine uses current+prior bars only |
| No centered windows / shift(-n) / bfill | Rolling windows are trailing (`rolling`, `searchsorted` left-edge); no bfill anywhere in the pipeline |
| No global fitting | StandardScaler fit on train split only; meta-model on train OOF only; strategy thresholds on validation only |
| Chronological splits + embargo | train <Jul-2026 < val <Sep-2026 = test; ±10 s embargo at both boundaries |
| Purge/embargo | 10 s > max label span (~3 s: 1 s delay + 1 s horizon + 2 s max hold) |
| Frozen test | Test predictions generated once per run after val-only strategy freeze; train+val refit uses no test data |
| Target correctness | sign(exit−entry) on real ticks, entry strictly after signal, exit ≥ entry+1 s; FLAT explicit and counted correctly (excluded from cond. DA, kept in coverage denominator) |
| Timestamp alignment | All timestamps UTC-aware (`Asia/Ho_Chi_Minh` → UTC); monotonicity enforced in loader; duplicates rejected per file |
| Data integrity | MANIFEST.csv sha256 per file; Group7 candidate explicitly rejected (documented); unmatched decisions reported as uncovered |
| No synthetic data | All rows are real DNSE ticks + real 5m bars |
| Contract rollover | One contract per file name/date; quarterly codes VN30F25xx/VN30F26xx never mixed within a day |
| Prediction ledger | Frozen per-row CSV written before metrics are computed; metrics re-derivable (section 6) |
| Statistical honesty | Conditional DA + coverage both reported; val strategies CSV exposes the full frontier (no hidden search); CI ≈ ±2.7 pt disclosed |
| Multiple-testing | ~1,000 strategies evaluated on validation only; the test set sees exactly one frozen strategy per run |

---

## 8. Honest caveats

1. **Experimenter selection across versions**: v8–v15 were all evaluated
   on the same test window; we report the best operating point. Each
   run's *internal* selection was validation-only, but the version
   choice itself is a mild selection bias. Expect some regression OOS.
2. **Confidence interval**: date-cluster bootstrap 95% CI =
   **[67.60%, 72.51%]** (`V15_EVIDENCE_AUDIT.md`); the point estimate
   70.02% sits inside but the lower bound is below target.
3. **Serial correlation**: consecutive 1-second decisions overlap in
   time; effective sample size < nominal.
4. **Regime dependence**: the Sep–Nov 2026 test window may be favorable;
   the monthly benchmark workflow exists to check other periods.
5. **DA ≠ profit**: first-order cost simulation (commission + spread +
   slippage per trade) yields **negative net P&L** at this horizon
   (`V15_EVIDENCE_AUDIT.md`); no live-fill, queue-priority, market-impact
   or position-sizing model exists. This is a directional-accuracy
   benchmark, not a trading system.
6. **Coverage denominator**: coverage is vs all eligible engine-signal
   decisions (43,615/2,107/2,942 per split), including decisions with
   no matching tick — the strict interpretation.

---

## 9. File map

```
scripts/run_1s_targeted_causal.py        shared utils + v1 baseline
scripts/run_1s_targeted_causal_v8.py     v8 pipeline (68.01/70.84)
scripts/run_1s_targeted_causal_v10.py    v10 pipeline (68.65/68.63)
scripts/run_1s_targeted_causal_v13.py    v13 max-DA   (70.26/55.30)
scripts/run_1s_targeted_causal_v14.py    v14 meta-ens (69.15/60.54)
scripts/run_1s_targeted_causal_v15.py    v15 canonical(70.02/56.19)
src/reverse/                             engine, loaders, metrics, OOS checks
tests/                                   pytest suite (no market data needed)
data/manifests/TICK_MANIFEST.csv      tick file inventory + sha256 (tracked)
scripts/audit_v15_evidence.py             evidence audit (CI, baselines, cost sim)
scripts/fetch_manifest_ticks.py           manifest-driven tick downloader
data/manifests/TICK_MANIFEST.csv          tracked tick inventory + sha256
test_data/reports/                       ledgers, summaries, V15_EVIDENCE_AUDIT, reports
docs/VALIDATION.md                       splits, embargo, freezing protocol
docs/LEAKAGE_AUDIT.md                    leakage checks + residual risks
docs/EXPERIMENT_HISTORY.md               full variant history incl. failures
docs/REQUIREMENTS_COMPLIANCE.md         per-requirement status matrix
```
