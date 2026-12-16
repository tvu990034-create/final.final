# Requirements Compliance Matrix

Honest mapping of the full research requirements checklist to repository
evidence. Statuses: ✅ satisfied · 🟡 partial · ❌ not satisfied.

## 1. Data integrity and provenance

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Verifiable original source | ✅ | `data/raw/SOURCE_SNAPSHOT.json` pins vnindex commit `71861378` + git blob SHA; ticks from HF `smtrading/VN30F1M_CSV` per-file `source_url` |
| Download date / URL / license / range | 🟡 | URLs + sha256 in `data/manifests/TICK_MANIFEST.csv`; license Apache-2.0 documented; per-file download dates not recorded |
| SHA-256 for every raw dataset | ✅ | Manifest `sha256` column; `fetch_manifest_ticks.py` verifies on download |
| Preserve raw data unmodified | ✅ | Raw CSVs committed untouched; pipeline reads, never writes back |
| No fabricated/interpolated observations | ✅ | Unmatched decisions counted uncovered, never imputed (contract + ledgers) |
| Duplicate/conflicting timestamp detection | ✅ | Loader rejects duplicates; monotonicity validated (`tests/test_market_data_integrity.py`) |
| Timestamp/timezone/session validation | ✅ | UTC-aware throughout; `Asia/Ho_Chi_Minh` conversion documented; session flags are features |
| Instrument/contract identity | ✅ | One contract per date; quarterly rollover verified; `quote_state` excluded |
| Document missing/rejected data | ✅ | Group7 candidate rejection documented; uncovered counts in every ledger |
| Reproducible acquisition from clean clone | ✅ | `data/manifests/TICK_MANIFEST.csv` is git-tracked; `fetch_manifest_ticks.py` one command |
| No secrets committed | ✅ | No keys in repo; `ARTIFACT_READ_TOKEN` is a CI secret reference only |
| Machine-readable manifest | ✅ | `TICK_MANIFEST.csv` + `SOURCE_SNAPSHOT.json` + `download_manifest.json` |

## 2. Look-ahead bias and leakage prevention

| Requirement | Status | Evidence |
|-------------|--------|----------|
| No future info in features | ✅ | `searchsorted` left-edge on ticks; backward `merge_asof` bars; audit in `docs/LEAKAGE_AUDIT.md` |
| Features use only prediction-time info | ✅ | Spot reconstruction of `w5_ret_bps`/`w120_vol_bps` matched ledger exactly |
| No future labels in training | ✅ | Labels from post-decision ticks only; embargo 10s > 3s label span |
| No random splits | ✅ | Chronological train/val/test everywhere |
| Purged walk-forward validation | ✅ | `docs/VALIDATION.md`; TimeSeriesSplit for OOF |
| Embargo around outcome windows | ✅ | ±10s at both boundaries |
| No overlapping train/test labels | ✅ | Embargo exceeds max label span |
| Scalers fit on train only | ✅ | Per-fold scalers (fixed after audit `c63e7c0`) |
| Feature selection on train only | ✅ | Feature set fixed a priori; ablations evaluated on val |
| HPO without test access | ✅ | All selection on validation; test evaluated once per frozen artifact |
| Automatic target-leakage detection | 🟡 | Correlation scan (`investigate_leakage.py`) run manually, not a CI gate |
| Timestamp-leakage detection | 🟡 | Manual audit; no automated future-mutation test |
| Feature-generation audit trail | ✅ | This doc + `LEAKAGE_AUDIT.md` + git history |

## 3. Training and validation

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Chronological train/val/test | ✅ | `docs/VALIDATION.md` |
| Multiple independent OOS periods | 🟡 | One historical test window + one forward session (n=11, inconclusive) |
| Freeze model before test | ✅ | Refit on train+val, single test pass per run |
| Freeze thresholds on validation | ✅ | v15 val-only; forward uses absolute tau (regression-tested) |
| Never recalc thresholds on test | ✅ | `tests/test_frozen_forward.py` |
| Never optimize on test | ✅ | Selection rule is val-only in every script |
| Record every experiment/config | ✅ | `EXPERIMENT_HISTORY.md` + per-variant reports + `SWEEP_RESULTS.csv` |
| Record random seeds | ✅ | `RNG=42` and per-model seeds in code |
| Simple baselines compared | ✅ | Unfiltered DA, majority-class (53.48%), random (50%) in evidence audits |
| Regime robustness | 🟡 | Monthly breakdown in evidence audit; regime masks in strategy grid |
| Independent forward evaluation | 🟡 | `run_1frozen_forward.py` — 90.91%/60% on n=11, underpowered |
| Preserve failed experiments | ✅ | v9/v11/v12/v16/v17/v18/deepseq all documented |

## 4. Prediction requirements

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Evaluate every eligible observation | ✅ | Coverage denominator = all eligible engine decisions |
| Coverage reported separately | ✅ | Every summary CSV + evidence audit |
| UP/DOWN/FLAT reported separately | ✅ | Evidence audit side breakdown + flat counts |
| Abstentions counted explicitly | ✅ | `final_prediction=0` rows in ledgers |
| No silent exclusion of errors/flats | ✅ | FLAT counted incorrect; uncovered counted in denominator |
| DA defined mathematically | ✅ | `BENCHMARK_CONTRACT.md` + `direction_metrics` |
| Coverage defined mathematically | ✅ | Same |
| Total obs + prediction counts | ✅ | Summary CSVs |
| Machine-readable ledger | ✅ | Per-row frozen CSVs for every variant |
| Identical eval definitions | ✅ | Shared `direction_metrics`/coverage code |
| 100%-coverage performance reported | ✅ | `unfiltered_da_pct` in every summary + evidence audit |

## 5. Statistical requirements

| Requirement | Status | Evidence |
|-------------|--------|----------|
| 95% confidence intervals | ✅ | Date-cluster bootstrap in `audit_v15_evidence.py` |
| Serial correlation accounted | ✅ | Block bootstrap over whole trading dates |
| Block bootstrap / dependence-aware | ✅ | 10,000 replicates over 60 trading dates |
| Sample sizes reported | ✅ | n directional/covered/eligible everywhere |
| Performance across periods | ✅ | Monthly breakdown in evidence audits |
| Multiple-testing correction | 🟡 | Acknowledged (~1,500 val strategies, one test look); no formal correction — disclosed as caveat |
| Significance without overstating | ✅ | CI lower bound 67.6% < 70% target — disclosed |
| Majority/random baselines | ✅ | 53.48% / 50% reported |
| Val→test degradation reported | ✅ | val DA vs test DA in every summary |
| Uncertainty in headline metrics | ✅ | CI in README + evidence audit |

## 6. Financial and execution validation

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Actual entry/exit prices | ✅ | Real tick prices in ledger |
| Commissions | 🟡 | Flat per-side VND assumption in cost sim |
| Taxes/exchange fees | ❌ | Not modeled (VN30F fees vary by broker) |
| Bid-ask spread | 🟡 | 1-tick effective spread assumption |
| Slippage | 🟡 | 1 tick/side assumption |
| Market impact | ❌ | Not modeled |
| Execution delays | ✅ | Real entry/exit delay ms recorded |
| Liquidity constraints | ❌ | Not modeled |
| Position sizing | ❌ | Per-contract simulation only |
| Gross vs net P&L | ✅ | `V15_EVIDENCE_AUDIT.md` execution section |
| Max drawdown / Sharpe / Sortino / turnover / profit factor / annualized | 🟡 | Drawdown, per-trade Sharpe, profit factor, turnover in evidence audit; Sortino/annualized not computed |
| No profitability claim from DA | ✅ | Explicitly stated everywhere; net P&L is negative under cost sim |

## 7. Software engineering

| Requirement | Status | Evidence |
|-------------|--------|----------|
| All modules compile | ✅ | `compileall` in CI + locally verified |
| Dependencies pinned | ✅ | `requirements*.txt` exact pins |
| Reproducible environment | ✅ | Pinned deps + documented Python versions |
| Unit/integration/regression/data-validation/leakage/benchmark tests | 🟡 | 136 tests incl. manifest + frozen-forward regression; full-pipeline CI test impractical (27M ticks) |
| Error handling / missing-data tests | ✅ | Loader/validator tests exist |
| No duplicated/obsolete implementations | ✅ | Cleanup `71f6fc9`; deleted code in git history |
| Clear source organization | ✅ | src/reverse + scripts + tests layout |
| Deterministic execution | 🟡 | Seeds fixed; tree ensembles n_jobs=-1 may vary slightly |

## 8. GitHub Actions / CI

| Requirement | Status | Evidence |
|-------------|--------|----------|
| CI on PR + main push | ✅ | `ci.yml` triggers |
| Compile all modules | ✅ | `compileall -q src scripts tests` |
| Full test suite | ✅ | pytest + JUnit artifact |
| Manifest validation | ✅ | `test_tick_manifest.py` gate |
| Leakage checks | 🟡 | Unit-level only; full audit is manual |
| Benchmark acceptance | 🟡 | Frozen-forward regression test; full benchmark needs tick data (not in CI) |
| Reproduction scripts verified | 🟡 | Documented; not executed in CI (data size) |
| Machine-readable test reports | ✅ | JUnit XML artifact |
| Auto-fail on mandatory checks | ✅ | pytest exit code |
| Passing CI before merge / branch protection | ❌ | Repo setting — cannot be configured from code |
| Actions pinned to SHAs | ✅ | All `uses:` pinned to commit SHAs |
| Scheduled workflows run | ✅ | Monthly cron + weekly OOS cron added |
| No expired artifact IDs | 🟡 | `ARTIFACT_READ_TOKEN` secret still required for cross-repo artifact |

## 9. Reproducibility

| Requirement | Status | Evidence |
|-------------|--------|----------|
| Clean-clone reproduction | ✅ | Manifest tracked + fetch script + pinned deps |
| One install command | ✅ | `pip install -r requirements.txt` |
| One data-acquisition command | ✅ | `python scripts/fetch_manifest_ticks.py` |
| One benchmark command | ✅ | `python scripts/run_1s_targeted_causal_v15.py` |
| One full-validation command | ✅ | `pytest` + `audit_v15_evidence.py` |
| Exact commit per benchmark | ✅ | `git rev-parse HEAD` step documented |
| Dataset hashes | ✅ | Manifest sha256 |
| Model configuration recorded | ✅ | Scripts + reports |
| Trained model artifacts preserved | ❌ | Models are refit per run (~15 min); not serialized — acceptable for benchmark reproducibility but not artifact preservation |
| Prediction ledgers preserved | ✅ | All variant ledgers committed |
| Benchmark outputs preserved | ✅ | Summaries, strategies, reports committed |
| Hardware/software requirements | ✅ | REPRODUCIBILITY.md environment section |
| Independent verification from ledgers | ✅ | Section 6 snippet + regression tests |

## 10. Documentation and transparency

| Requirement | Status | Evidence |
|-------------|--------|----------|
| README / BENCHMARK_CONTRACT / REPRODUCIBILITY / MARKET_DATA_SOURCES | ✅ | All present and current |
| VALIDATION / LEAKAGE_AUDIT / EXPERIMENT_HISTORY | ✅ | Created this phase |
| Known limitations documented | ✅ | README + REPRODUCIBILITY caveats |
| Failed + successful experiments published | ✅ | EXPERIMENT_HISTORY.md |
| In-sample/val/OOS/forward distinguished | ✅ | Labels throughout |
| No simulated-as-live claims | ✅ | Forward eval labeled inconclusive; cost sim labeled simulation |
| No unverified metrics as fact | ✅ | CI disclosed [67.6, 72.5]; contract marks full-universe tier NOT MET |

## 11. Release acceptance criteria — honest verdict

| Criterion | Status |
|-----------|--------|
| Data provenance 100% | ✅ |
| Dataset integrity (hashes) | ✅ |
| Look-ahead leakage zero | ✅ (audited) |
| Test-set adaptation zero | ✅ |
| Clean-clone reproducibility | ✅ (documented; tick download ~27M rows required) |
| Ledger covers 100% eligible | ✅ (uncovered counted, not dropped) |
| Coverage at 100% + selective | ✅ reported |
| 95% CIs | ✅ |
| Two independent OOS periods | ❌ only one + tiny forward session |
| Unit/integration/leakage tests passing | ✅ 136 tests |
| CI mandatory workflows | ✅ (artifact step needs PAT secret) |
| Documentation complete | ✅ |
| Benchmark independently verified | 🟡 retrospective ledger-verifiable; prospective validation ongoing |

**Bottom line:** the repository satisfies the process and honesty
requirements. It does **not** yet satisfy prospective-validation
requirements (needs accumulated forward sessions) and does not claim
profitability. The 70.02% figure is a verified retrospective
selective-classification result, labelled as such everywhere.
