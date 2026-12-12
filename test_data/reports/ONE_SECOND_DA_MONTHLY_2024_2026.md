# VN30F1M — 1-second DA by month

> **Frozen prediction stream, freshly rematched and verified.** GitHub Actions run [#48983231181](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48983231181) rematched the prior standalone 1-second prediction stream against the pinned raw DNSE tick archive and compared every scored row to the original standalone ledger from [run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619). The prediction stream was not refit in this monthly audit. Exact reproduction passed: 11,031/11,031 entry IDs, predictions, targets, flat/correct flags, entry/exit prices and timestamps matched. This is a historical replay and data-rematching audit, not a new model fit or prospective holdout.

- Merged benchmark commit: `b5fc1e9a85b3dfb21820e31c1b33dffdb6ceffe9`
- 2023 eligible fit rows: 11,103
- 2024+ OOS decision universe: 35,969
- Scored 1-second observations: 11,031; uncovered: 24,938
- Full-universe coverage: **30.67%** (100% target: **NOT MET**)
- DA on matched subset: **39.18%**; flat outcomes count incorrect
- Flat rate on matched subset: 32.51%

## Annual summary

| Year | Eligible decisions | Scored at 1s | Uncovered | Coverage | Correct | Flat (wrong) | DA on scored subset | 95% daily-cluster CI |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 2024 | 12,742 | 0 | 12,742 | 0.00% | 0 | 0 | N/A | — |
| 2025 | 12,347 | 2,771 | 9,576 | 22.44% | 1,050 | 941 | 37.89% | [36.21%, 39.50%] |
| 2026 | 10,880 | 8,260 | 2,620 | 75.92% | 3,272 | 2,645 | 39.61% | [38.52%, 40.79%] |

## Monthly results

| Month | Eligible | Scored | Uncovered | Coverage | Correct | Flat (wrong) | DA on scored subset | 95% daily-cluster CI | Status |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| 2024-01 | 1,121 | 0 | 1,121 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-02 | 815 | 0 | 815 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-03 | 1,071 | 0 | 1,071 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-04 | 968 | 0 | 968 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-05 | 1,122 | 0 | 1,122 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-06 | 1,020 | 0 | 1,020 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-07 | 1,173 | 0 | 1,173 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-08 | 1,121 | 0 | 1,121 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-09 | 967 | 0 | 967 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-10 | 1,173 | 0 | 1,173 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-11 | 1,071 | 0 | 1,071 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2024-12 | 1,120 | 0 | 1,120 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-01 | 860 | 0 | 860 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-02 | 1,020 | 0 | 1,020 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-03 | 1,071 | 0 | 1,071 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-04 | 1,014 | 0 | 1,014 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-05 | 980 | 0 | 980 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-06 | 1,029 | 0 | 1,029 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-07 | 1,127 | 0 | 1,127 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-08 | 1,028 | 0 | 1,028 | 0.00% | 0 | 0 | N/A | — | NO TICK MATCHES |
| 2025-09 | 980 | 417 | 563 | 42.55% | 149 | 141 | 35.73% | [32.54%, 39.05%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2025-10 | 1,127 | 905 | 222 | 80.30% | 338 | 303 | 37.35% | [35.20%, 39.67%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2025-11 | 984 | 748 | 236 | 76.02% | 313 | 243 | 41.84% | [38.35%, 44.85%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2025-12 | 1,127 | 701 | 426 | 62.20% | 250 | 254 | 35.66% | [31.66%, 39.92%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-01 | 980 | 746 | 234 | 76.12% | 279 | 246 | 37.40% | [33.73%, 41.25%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-02 | 735 | 531 | 204 | 72.24% | 196 | 187 | 36.91% | [33.53%, 39.96%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-03 | 1,078 | 864 | 214 | 80.15% | 322 | 259 | 37.27% | [34.22%, 40.38%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-04 | 980 | 749 | 231 | 76.43% | 289 | 245 | 38.58% | [35.24%, 42.35%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-05 | 980 | 718 | 262 | 73.27% | 290 | 222 | 40.39% | [36.54%, 44.10%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-06 | 1,078 | 725 | 353 | 67.25% | 261 | 266 | 36.00% | [33.66%, 38.34%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-07 | 1,127 | 804 | 323 | 71.34% | 312 | 241 | 38.81% | [35.60%, 41.98%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-08 | 980 | 745 | 235 | 76.02% | 307 | 210 | 41.21% | [37.64%, 44.81%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-09 | 980 | 800 | 180 | 81.63% | 335 | 259 | 41.88% | [37.97%, 45.81%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-10 | 1,079 | 858 | 221 | 79.52% | 372 | 286 | 43.36% | [39.03%, 47.84%] | PARTIAL — DA IS MATCHED SUBSET ONLY |
| 2026-11 | 883 | 720 | 163 | 81.54% | 309 | 224 | 42.92% | [39.92%, 46.90%] | PARTIAL — DA IS MATCHED SUBSET ONLY |

## Interpretation

- DA is the proportion of correct predictions among rows with a valid one-second entry and exit trade. Flat targets count as incorrect.
- Coverage is scored one-second rows divided by every source decision bar in the month. Missing dates and unmatched entry/exit ticks remain uncovered.
- Therefore, DA percentages are matched-subset DA, not full-universe DA. No month in the tested period reaches 100% coverage.
- No 2024 tick data is present in the pinned public DNSE archive; Jan–Aug 2025 also have no archive coverage. Those months are N/A for DA, not 0% DA.
- The source 5-minute OHLCV data ends 2026-11-26. Although the tick archive extends through 2026-12-11, no model decisions exist after that source-data end.

## Group7 historical tick candidate (not admitted to canonical DA)

- Rows: 2,147,855; first/last: 2021-01-15T10:29:55.249470 to 2023-12-20T14:45:16.676452; contracts: 36.
- Missing quantity: 97,705 (4.55%). Duplicate timestamp+contract rows: 0; out-of-order timestamps: 5.
- The source does not document timezone or contract roll methodology. Since the current engine requires OHLCV volume and the historical feed has missing quantity, the file is kept as a candidate and not mixed into the DA benchmark.
- Monthly inventory is provided separately in `GROUP7_CANDIDATE_MONTHLY_INVENTORY.csv`.

## Fresh rerun, reference equality and reproducibility

- Frozen-reference monthly benchmark workflow: [run #48983231181](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48983231181).
- Earlier source archive audit workflow: [run #48981785788](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48981785788).
- Reference benchmark workflow: [run #48939052619](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48939052619).
- Frozen-reference equality: 11,031 reference rows == 11,031 rematched rows; entry ID set equal; predictions, targets, flat/correct labels, entry/exit timestamps and entry/exit prices equal.
- Row-level rematched ledger is attached to Actions run #48983231181 as `ONE_SECOND_DA_LEDGER_LATEST.csv`.
- Original standalone 1-second reference-ledger SHA-256: `b64683269be58251aac2a697b7b3da24ba3784367a3f5576f58ad53f47fa2df0` (CSV shape differs; equality is checked field-by-field, not by file hash).
- Primary OHLCV SHA-256: `f9bdebb3c55628e4fd4e111cd9937a9ac49b73edb1bde08b2254d4f786e55ff6`.
- Public DNSE tick revision: `5a2e583e8cfc7c8601e90678f56cc0a39fc52d46`; 294 files / 27,168,294 ticks overlap the OOS decision range through 2026-11-26.
- Download and audit workflow: [run #48979790157](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48979790157); latest monthly rerun re-downloaded both datasets and completed both source audits.
- Reproduction is retrospective, not independent prospective validation.
