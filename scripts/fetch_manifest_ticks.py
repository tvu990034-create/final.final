"""Fetch canonical tick files listed in external/data/data/MANIFEST.csv.

Downloads each file from its source_url into external/data/data/<year>/
and verifies the sha256 checksum. This reproduces the exact dataset the
benchmark pipelines consume (see docs/REPRODUCIBILITY.md section 3.2).

Usage:
    python scripts/fetch_manifest_ticks.py [--manifest PATH] [--workers N]
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "external" / "data" / "data" / "MANIFEST.csv"
DEFAULT_DEST = ROOT / "external" / "data" / "data"


def fetch_one(row: pd.Series, dest_root: Path) -> dict:
    year = str(row["year"])
    filename = str(row["filename"])
    target = dest_root / year / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        digest = hashlib.sha256(target.read_bytes()).hexdigest()
        return {"file": filename, "status": "cached", "sha256_ok": digest == row["sha256"]}
    try:
        urllib.request.urlretrieve(str(row["source_url"]), target)
    except Exception as exc:  # noqa: BLE001 - report and continue
        return {"file": filename, "status": f"error: {exc}", "sha256_ok": False}
    digest = hashlib.sha256(target.read_bytes()).hexdigest()
    ok = digest == row["sha256"]
    if not ok:
        target.unlink(missing_ok=True)
    return {"file": filename, "status": "downloaded", "sha256_ok": ok}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--dest", default=str(DEFAULT_DEST))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    manifest = pd.read_csv(args.manifest)
    dest = Path(args.dest)
    print(f"Manifest rows: {len(manifest)}  dest: {dest}")

    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(fetch_one, row, dest) for _, row in manifest.iterrows()]
        for i, fut in enumerate(as_completed(futs), 1):
            results.append(fut.result())
            if i % 25 == 0 or i == len(manifest):
                print(f"  {i}/{len(manifest)} processed")

    ok = sum(1 for r in results if r["sha256_ok"])
    bad = [r for r in results if not r["sha256_ok"]]
    print(f"\nsha256 verified: {ok}/{len(manifest)}")
    for r in bad[:20]:
        print(f"  FAIL {r['file']}: {r['status']}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
