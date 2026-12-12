# Test data — VN30F1M 1-second DA

Raw market files are downloaded here for audit and benchmark experiments. They are excluded from Git because they are large; CI stores them as workflow artifacts.

## Sources

1. **DNSE public tick archive** — smtrading/VN30F1M_CSV, pinned at revision 5a2e583e8cfc7c8601e90678f56cc0a39fc52d46. The Hub reports 28,570,664 rows and first visible trade on 2025-09-15. Primary source for current 2025–2026 tick benchmark.
2. **Group7 historical tick candidate** — algotrade-education/Group7 publishes a Google Drive CSV. Its README says tick data came from a private SQL database and was used for 2021–2023. Treat as third-party/unverified until dates, contract identity, completeness and timestamp semantics are audited.
3. **DNSE authenticated history API** — official historical-trade endpoint documented at https://developers.dnse.com.vn/docs/dnse/get-history-trades/. After rotating the exposed key pair, credentials may be stored only as GitHub Actions secrets named DNSE_API_KEY and DNSE_API_SECRET. Never put them in code, logs, arguments or artifacts.

## Download and audit

    python -m pip install -r requirements-data.txt
    python scripts/download_test_data.py
    python scripts/audit_test_data.py

Outputs:
- raw/huggingface_dnse/: pinned public DNSE CSV.GZ files
- raw/group7_candidate/group7_vn30f1m_ticks.csv: third-party historical candidate
- download_manifest.json: source revisions, file sizes and SHA-256 hashes
- audit_report.json: columns, row counts, timestamp ranges and parse failures

## Admission rules

- Keep original source files unchanged.
- Preserve contract symbols and source row order.
- Verify timezone and actual contract expiry/roll boundaries before merging.
- Do not infer aggressor side from undocumented values.
- Do not interpolate trades, fabricate one-second prices or silently remove missing intervals.
- A source is not accepted merely because it downloads successfully.
- 100% coverage is only reportable after the eligible evaluation universe is predeclared and every eligible decision has auditable entry and one-second exit reference prices. Coverage on a matched subset is not full-universe coverage.

## References

- DNSE historical trades: https://developers.dnse.com.vn/docs/dnse/get-history-trades/
- DNSE authentication: https://developers.dnse.com.vn/docs/guide/faq/
- Group7 source notes: https://github.com/algotrade-education/Group7
- DNSE public archive: https://huggingface.co/datasets/smtrading/VN30F1M_CSV


## Verified acquisition and monthly coverage audit (12 December 2026)

The completed GitHub Actions acquisition run downloaded:
- **DNSE public archive:** 305 daily compressed files, 28,570,664 trade rows, 2025-09-15 through 2026-12-11.
- **Group7 historical candidate:** 2,147,855 rows, 2021-01-15 through 2023-12-20, 36 contract symbols.

The Group7 file passed basic timestamp/price parsing and has zero duplicate (timestamp, contract) keys, but it is **not accepted** for canonical 1-second DA:
- source timezone and contract roll rule are undocumented;
- 97,705 quantity values are missing (4.55%);
- the current engine consumes OHLCV volume, and the 2023 period was used for model development/selection.

The verified benchmark has 35,969 eligible OOS decisions and 11,031 matched 1-second rows: **30.67% full-universe coverage**. The old 100% figure referred only to the matched subset and must not be called full decision-universe coverage.

See reports/ONE_SECOND_DA_MONTHLY_2024_2026.md for DA and coverage by month from 2024-01 through 2026-11, and reports/GROUP7_CANDIDATE_MONTHLY_INVENTORY.csv for candidate raw-tick availability.


## Latest monthly benchmark rerun (12 December 2026)

GitHub Actions run [#48981785788](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48981785788) completed successfully:
- tick-matching unit tests: PASS;
- pinned DNSE and Group7 downloads: PASS;
- monthly/yearly 1-second benchmark: PASS;
- exact row-level reference equality: PASS (11,031/11,031 rows: IDs, predictions, targets, flat/correct labels, prices and timestamps);
- DNSE source audit: PASS;
- Group7 candidate audit: PASS.

Result: 39.18% DA on the matched subset (11,031 rows), but only 30.67% coverage of the full 35,969-decision OOS universe. The 100% coverage acceptance gate remains **NOT MET**. The monthly report, year/month CSVs and full row ledger are attached to the Actions artifact `monthly-one-second-da`.


## Frozen-reference monthly benchmark rerun (12 December 2026)

Run [#48983231181](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48983231181) re-matches the frozen standalone 1-second prediction ledger to raw DNSE trades. It does not refit the stochastic ML models. Unit tests and the monthly benchmark step passed, and all 11,031 matched rows reproduce the reference IDs, predictions, labels, prices and timestamps exactly. The complete source audit had already passed in [run #48981785788](https://github.com/tvu990034-create/reverse-1-second/actions/runs/48981785788).

The latest verified metrics remain 39.18% DA on 11,031 matched rows, with 30.67% coverage over all 35,969 OOS decisions. The 100% full-universe coverage gate is not met.
