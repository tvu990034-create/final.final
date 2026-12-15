"""Validation tests for the tracked tick-data manifest.

The manifest at data/manifests/TICK_MANIFEST.csv is the machine-readable
record of every raw tick file used by the canonical pipeline. These tests
verify its schema and integrity properties without downloading data.
"""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "manifests" / "TICK_MANIFEST.csv"

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REQUIRED_COLS = {"year", "date", "filename", "bytes", "sha256", "source_url"}


@pytest.fixture(scope="module")
def manifest() -> pd.DataFrame:
    assert MANIFEST.exists(), "tracked tick manifest missing"
    return pd.read_csv(MANIFEST)


def test_manifest_has_required_schema(manifest: pd.DataFrame) -> None:
    assert REQUIRED_COLS.issubset(set(manifest.columns))
    assert len(manifest) > 0


def test_manifest_sha256_format(manifest: pd.DataFrame) -> None:
    bad = manifest[~manifest["sha256"].astype(str).str.match(SHA256_RE)]
    assert bad.empty, f"invalid sha256 entries: {bad['filename'].tolist()}"


def test_manifest_no_duplicate_files(manifest: pd.DataFrame) -> None:
    dup = manifest[manifest.duplicated(subset=["year", "filename"], keep=False)]
    assert dup.empty, f"duplicate manifest rows: {dup['filename'].tolist()}"


def test_manifest_source_urls(manifest: pd.DataFrame) -> None:
    urls = manifest["source_url"].astype(str)
    assert urls.str.startswith("https://").all()
    assert urls.str.contains("huggingface.co").all()


def test_manifest_dates_are_trading_days(manifest: pd.DataFrame) -> None:
    dates = pd.to_datetime(manifest["date"])
    assert dates.dt.dayofweek.lt(5).all()  # no weekend dates
    assert (dates.dt.year.astype(str) == manifest["year"].astype(str)).all()


def test_manifest_matches_external_inventory() -> None:
    """If external tick data is present, every manifest file must exist on disk."""
    ext = ROOT / "external" / "data" / "data"
    if not ext.exists():
        pytest.skip("external tick data not present (clean clone)")
    manifest = pd.read_csv(MANIFEST)
    missing = [
        f"{row.year}/{row.filename}"
        for row in manifest.itertuples()
        if not (ext / str(row.year) / row.filename).exists()
    ]
    assert not missing, f"manifest files missing on disk: {missing[:5]}"
