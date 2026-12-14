#!/usr/bin/env python3
"""Re-run the frozen 1-second signal stream against the canonical yearly data repo."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, re, shutil
from pathlib import Path
import pandas as pd
from scripts.run_monthly_1s_benchmark import TICK_TZ, compare_reference, discover_tick_files, match_one_second, read_tick_files

HORIZON = "1s"
MAX_DELAY_MS = 1000.0

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()

def year_from_filename(filename: str) -> int:
    match = re.search(r"(20\d{6})", filename)
    if not match:
        raise ValueError(f"cannot find YYYYMMDD in {filename}")
    return int(match.group(1)[:4])

def score_summary(frame: pd.DataFrame) -> dict:
    flat = frame["flat"].astype(bool)
    directional = frame.loc[~flat]
    total = int(len(directional))
    correct = int(directional["correct"].astype(bool).sum())
    return {
        "correct": correct,
        "directional_outcomes": total,
        "wrong_directional": total - correct,
        "conditional_da_pct": (100.0 * correct / total) if total else None,
    }

def run(args: argparse.Namespace) -> dict:
    data_repo = args.data_repo.resolve()
    data_root = data_repo / "data"
    data_manifest_path = data_root / "MANIFEST.csv"
    reference_dir = args.reference_dir.resolve()
    reference_ledger_path = reference_dir / "TICK_HORIZON_COMPARISON_STANDALONE_LEDGER.csv"
    reference_report_path = reference_dir / "TICK_HORIZON_COMPARISON_LATEST.json"
    for path in (data_manifest_path, reference_ledger_path, reference_report_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    reference_report = json.loads(reference_report_path.read_text(encoding="utf-8"))
    if reference_report.get("engine_id") != "engine":
        raise ValueError("reference ledger is not from the frozen engine")
    original_file_hashes = {
        Path(item["path"]).name: item["sha256"]
        for item in reference_report["tick_data"]["files"]
    }

    reference = pd.read_csv(reference_ledger_path)
    if "horizon" not in reference.columns:
        raise ValueError("reference ledger does not contain horizon")
    one_second_reference = (
        reference.loc[reference["horizon"].astype(str).eq(HORIZON)]
        .sort_values("entry_id").reset_index(drop=True)
    )
    if one_second_reference.empty:
        raise ValueError("reference ledger has no 1-second rows")

    decisions = one_second_reference[["entry_id", "decision_time_utc", "prediction"]].copy()
    decisions["entry_id"] = pd.to_numeric(decisions["entry_id"], errors="raise").astype("int64")
    decisions["prediction"] = pd.to_numeric(decisions["prediction"], errors="raise").astype("int8")
    decisions["decision_time"] = pd.to_datetime(decisions["decision_time_utc"], utc=True, errors="raise")
    decisions = decisions[["entry_id", "decision_time", "prediction"]]
    if decisions["entry_id"].duplicated().any():
        raise ValueError("1-second reference decision IDs are not unique")

    local_decisions = decisions["decision_time"].dt.tz_convert(TICK_TZ)
    first_date, last_date = local_decisions.min().date(), local_decisions.max().date()
    source_manifest = pd.read_csv(data_manifest_path, dtype={"filename": str, "sha256": str})
    source_manifest["date"] = pd.to_datetime(source_manifest["date"], errors="raise").dt.date
    selected = (
        source_manifest.loc[source_manifest["date"].between(first_date, last_date)]
        .sort_values(["date", "filename"]).reset_index(drop=True)
    )
    if selected.empty:
        raise ValueError("no canonical daily tick files overlap the reference dates")

    selected_names = set(selected["filename"].astype(str))
    reference_names = set(original_file_hashes)
    missing_reference_files = sorted(reference_names - selected_names)
    unexpected_data_files = sorted(selected_names - reference_names)
    if missing_reference_files or unexpected_data_files:
        raise AssertionError(
            "The data repo file set differs from the frozen reference input. "
            f"Missing from data repo: {missing_reference_files[:5]}; "
            f"unexpected files: {unexpected_data_files[:5]}"
        )

    tick_dir = args.output_dir / "selected_canonical_ticks"
    if tick_dir.exists():
        shutil.rmtree(tick_dir)
    tick_dir.mkdir(parents=True, exist_ok=True)

    actual_source_hashes = {}
    for row in selected.to_dict("records"):
        year, filename = int(row["year"]), str(row["filename"])
        source_path = data_root / str(year) / filename
        if not source_path.is_file():
            raise FileNotFoundError(source_path)
        actual_sha = sha256_file(source_path)
        if actual_sha != str(row["sha256"]):
            raise AssertionError(f"data repo manifest SHA-256 mismatch: {filename}")
        if actual_sha != original_file_hashes[filename]:
            raise AssertionError(f"frozen benchmark SHA-256 mismatch: {filename}")
        actual_source_hashes[filename] = actual_sha
        (tick_dir / filename).symlink_to(source_path.resolve())

    files = discover_tick_files(tick_dir, local_decisions.min(), local_decisions.max())
    ticks, file_manifest = read_tick_files(files)
    loaded_hashes = {item["file"]: item["sha256"] for item in file_manifest}
    if loaded_hashes != actual_source_hashes:
        raise AssertionError("loaded tick file manifest differs from verified source files")

    matched = match_one_second(decisions, ticks, MAX_DELAY_MS)
    reference_check = compare_reference(matched, reference_ledger_path)
    if len(matched) != len(decisions):
        raise AssertionError(f"re-match produced {len(matched)} rows for {len(decisions)} frozen 1-second rows")

    matched["decision_time_local"] = pd.to_datetime(matched["decision_time_utc"], utc=True).dt.tz_convert(TICK_TZ)
    matched["year"] = matched["decision_time_local"].dt.year.astype(int)
    yearly_results = [
        {"year": int(year), **score_summary(frame)}
        for year, frame in matched.groupby("year", sort=True)
    ]
    overall = score_summary(matched)

    files_by_year, manifest_by_name = {}, {
        str(row["filename"]): row for row in selected.to_dict("records")
    }
    for item in file_manifest:
        filename = item["file"]
        year = year_from_filename(filename)
        bucket = files_by_year.setdefault(
            year, {"year": year, "files": 0, "tick_rows": 0, "first_date": None, "last_date": None}
        )
        source_date = pd.to_datetime(manifest_by_name[filename]["date"]).date().isoformat()
        bucket["files"] += 1
        bucket["tick_rows"] += int(item["rows"])
        bucket["first_date"] = source_date if bucket["first_date"] is None else min(bucket["first_date"], source_date)
        bucket["last_date"] = source_date if bucket["last_date"] is None else max(bucket["last_date"], source_date)

    report = {
        "title": "VN30F1M one-second conditional directional accuracy",
        "metric": "Conditional DA = correct directional outcomes / all non-FLAT matched outcomes",
        "horizon_seconds": 1,
        "max_entry_delay_ms": MAX_DELAY_MS,
        "max_exit_delay_ms": MAX_DELAY_MS,
        "flat_treatment": "FLAT outcomes are excluded from both the conditional-DA numerator and denominator",
        "overall": overall,
        "by_year": yearly_results,
        "signal_stream": {
            "engine_id": reference_report["engine_id"],
            "design": reference_report["benchmark_design"],
            "training": reference_report["training"],
            "decision_start_local": local_decisions.min().isoformat(),
            "decision_end_local": local_decisions.max().isoformat(),
            "reference_rows_rematched": int(len(matched)),
            "reference_equality_check": reference_check,
        },
        "data_source": {
            "repository": "https://github.com/tvu990034-create/data",
            "checkout_commit": os.environ.get("DATA_REPO_SHA"),
            "path_pattern": "data/YYYY/*.csv.gz",
            "dataset": "Canonical daily Hugging Face matched-trade tick files only",
            "timezone_assumption": TICK_TZ,
            "date_start": first_date.isoformat(),
            "date_end": last_date.isoformat(),
            "source_manifest_sha256": sha256_file(data_manifest_path),
            "verified_files": len(file_manifest),
            "sha256_matches_data_manifest": True,
            "sha256_matches_frozen_reference": True,
            "by_year": [files_by_year[y] for y in sorted(files_by_year)],
            "files": file_manifest,
        },
        "excluded_sources": [
            "2021-2023 tick candidates are excluded because source timezone/contract methodology and/or quantity completeness are unresolved.",
            "2022 and 2024 quote-state partitions are not matched-trade tick tapes and are excluded.",
            "OHLCV bars are not used as one-second execution prices.",
        ],
        "limitations": [
            "The frozen engine signal is generated from five-minute OHLCV bars and selected on 2023 data; this is a one-second outcome horizon, not a separately trained one-second model.",
            "Only non-FLAT matched outcomes enter Conditional DA.",
            "Real-trade prices are used; no interpolation or synthetic prices are created.",
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "CONDITIONAL_DA_1S_LATEST.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8"
    )
    with (args.output_dir / "CONDITIONAL_DA_1S_BY_YEAR.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["year", "correct", "directional_outcomes", "wrong_directional", "conditional_da_pct"])
        writer.writeheader()
        writer.writerows(yearly_results)
    with (args.output_dir / "CONDITIONAL_DA_1S_FILES.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["year", "date", "file", "rows", "bytes", "sha256", "first_tick_utc", "last_tick_utc"])
        writer.writeheader()
        for item in file_manifest:
            filename = item["file"]
            source_row = manifest_by_name[filename]
            writer.writerow({"year": int(source_row["year"]), "date": source_row["date"], **item})

    md = [
        "# VN30F1M — 1-second Conditional DA", "",
        f"- Overall: **{overall['correct']:,} / {overall['directional_outcomes']:,} = {overall['conditional_da_pct']:.2f}%**",
        "- Conditional DA excludes FLAT outcomes from the denominator.",
        "- Exact one-second horizon; first real trade strictly after decision for entry, then first real trade at or after entry + 1 second for exit.",
        "- Entry and exit matching limits: 1,000 ms each. No interpolation or synthetic prices.",
        f"- Frozen reference equality: **PASS** ({reference_check['new_rows']:,} / {reference_check['reference_rows']:,} rows; IDs, predictions, targets, prices, and timestamps match).",
        "", "## Conditional DA by decision year", "",
        "| Year | Correct / directional outcomes | Conditional DA |", "|---:|---:|---:|",
    ]
    for row in yearly_results:
        md.append(f"| {row['year']} | {row['correct']:,} / {row['directional_outcomes']:,} | **{row['conditional_da_pct']:.2f}%** |")
    md += [
        "", "## Canonical tick data loaded from the data repository", "",
        "| Year | Year-folder files | Tick rows read | First file date | Last file date |", "|---:|---:|---:|---|---|",
    ]
    for row in report["data_source"]["by_year"]:
        md.append(f"| {row['year']} | {row['files']:,} | {row['tick_rows']:,} | {row['first_date']} | {row['last_date']} |")
    md += [
        "", f"- Data repository commit: {report['data_source']['checkout_commit'] or 'not recorded'}.",
        f"- Data manifest SHA-256: {report['data_source']['source_manifest_sha256']}.",
        "- Individual filenames and SHA-256 values are recorded in CONDITIONAL_DA_1S_FILES.csv.",
        "- Only canonical daily trade-tick files under data/2025/ and data/2026/ are admitted. Candidate/quote-state sources and OHLCV bars are excluded.",
        "", "## Important interpretation", "",
        "This is a frozen five-minute engine signal evaluated against the one-second tick-price move. It is not an independently trained one-second prediction model.", "",
    ]
    (args.output_dir / "CONDITIONAL_DA_1S_LATEST.md").write_text("\n".join(md), encoding="utf-8")

    print(json.dumps({
        "overall": overall,
        "by_year": yearly_results,
        "data_by_year": report["data_source"]["by_year"],
        "files_verified": len(file_manifest),
        "reference_check": reference_check,
    }, indent=2, ensure_ascii=False))
    return report

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-run one-second Conditional DA using canonical yearly tick files from the data repository.")
    parser.add_argument("--data-repo", type=Path, default=Path("external/data"))
    parser.add_argument("--reference-dir", type=Path, default=Path("test_data/reference"))
    parser.add_argument("--output-dir", type=Path, default=Path("test_data/reports"))
    return parser.parse_args()

if __name__ == "__main__":
    run(parse_args())
