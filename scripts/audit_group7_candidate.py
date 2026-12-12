from __future__ import annotations
import argparse
import json
from pathlib import Path
import pandas as pd


def audit(path: Path, output_dir: Path) -> dict:
    df = pd.read_csv(path)
    required = {"datetime", "tickersymbol", "price", "quantity"}
    missing = required.difference(c.lower() for c in df.columns)
    if missing:
        raise ValueError(f"Group7 file missing required fields: {sorted(missing)}")
    cols = {c.lower(): c for c in df.columns}
    ts = pd.to_datetime(df[cols["datetime"]], errors="coerce")
    symbols = df[cols["tickersymbol"]].astype("string")
    prices = pd.to_numeric(df[cols["price"]], errors="coerce")
    qty = pd.to_numeric(df[cols["quantity"]], errors="coerce")
    if ts.isna().any() or prices.isna().any():
        raise ValueError("invalid timestamps/prices found; preserve file and investigate")

    month = ts.dt.strftime("%Y-%m")
    date = ts.dt.strftime("%Y-%m-%d")
    inventory = pd.DataFrame({
        "month": month,
        "date": date,
        "symbol": symbols,
        "quantity": qty,
    }).groupby("month").agg(
        tick_rows=("symbol", "size"),
        trading_dates=("date", "nunique"),
        contract_symbols=("symbol", "nunique"),
        quantity_present=("quantity", "count"),
        quantity_missing=("quantity", lambda x: int(x.isna().sum())),
    ).reset_index()
    inventory["quantity_missing_pct"] = inventory.quantity_missing / inventory.tick_rows * 100.0

    # Do not sort or deduplicate before these checks: source-order defects are evidence.
    duplicate_keys = int(df.duplicated([cols["datetime"], cols["tickersymbol"]]).sum())
    out_of_order = int((ts.diff() < pd.Timedelta(0)).sum())
    symbols_found = sorted(symbols.dropna().unique().tolist())
    quantity_missing = int(qty.isna().sum())
    report = {
        "source": "algotrade-education/Group7 public Google Drive file",
        "file": str(path),
        "rows": int(len(df)),
        "first_timestamp": ts.min().isoformat(),
        "last_timestamp": ts.max().isoformat(),
        "timezone_documented": False,
        "timestamp_precision": "microsecond text values observed; source clock/timezone not documented",
        "distinct_contract_symbols": len(symbols_found),
        "contract_symbols": symbols_found,
        "missing_timestamp_rows": int(ts.isna().sum()),
        "missing_price_rows": int(prices.isna().sum()),
        "nonpositive_price_rows": int((prices <= 0).sum()),
        "missing_quantity_rows": quantity_missing,
        "missing_quantity_pct": float(qty.isna().mean() * 100.0),
        "negative_quantity_rows": int((qty < 0).sum()),
        "duplicate_datetime_contract_rows": duplicate_keys,
        "out_of_order_timestamp_rows": out_of_order,
        "contract_roll_rule_documented": False,
        "admitted_to_canonical_1s_da": False,
        "rejection_reasons": [
            "timezone/clock basis is not documented",
            "front-month selection and expiry/roll methodology are not documented",
            "quantity is missing in a non-trivial share of rows, while the active engine consumes OHLCV volume",
            "2023 was part of the existing engine's development/selection period, so scoring the existing frozen model on 2023 would not be an independent OOS test",
        ],
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "GROUP7_HISTORICAL_TICK_AUDIT.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    inventory.to_csv(output_dir / "GROUP7_CANDIDATE_MONTHLY_INVENTORY.csv", index=False)
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit the third-party Group7 historical VN30F1M tick candidate.")
    parser.add_argument("--input", type=Path, default=Path("test_data/raw/group7_candidate/group7_vn30f1m_ticks.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("test_data/reports"))
    args = parser.parse_args()
    result = audit(args.input, args.output_dir)
    print(json.dumps({k: result[k] for k in (
        "rows", "first_timestamp", "last_timestamp", "distinct_contract_symbols",
        "missing_quantity_rows", "missing_quantity_pct", "duplicate_datetime_contract_rows",
        "out_of_order_timestamp_rows", "admitted_to_canonical_1s_da")}, indent=2))


if __name__ == "__main__":
    main()
