"""Evidence audit for the v15 selective conditional-DA result.

Reads the committed v15 test ledger and produces a machine-readable +
markdown evidence report covering the statistical and execution
requirements that cannot be verified from headline metrics alone:

- selective DA / coverage recomputed from the ledger (no retraining)
- unfiltered (100%-coverage) DA for the same rows
- 95% CI via block bootstrap over whole Vietnam-local trading dates
  (dependence-aware: all decisions of a date move together)
- monthly and UP/DOWN/FLAT breakdowns
- majority-class and random baselines
- simulated execution economics: gross vs net P&L under explicit,
  configurable cost assumptions (commission, spread, slippage).
  This is a simulation on trade prices, NOT live-fill validation.

Usage:
    python scripts/audit_v15_evidence.py [--ledger PATH] [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LEDGER = ROOT / "test_data" / "reports" / "ONE_SECOND_TARGETED_CAUSAL_V15_LEDGER.csv"
DEFAULT_OUT = ROOT / "test_data" / "reports"

# VN30F1M contract specification (documented assumptions, not live fills)
POINT_VALUE_VND = 100_000.0        # VND per 1.00 index point per contract
TICK_SIZE = 0.1                    # index points
DEFAULT_COMMISSION_VND_PER_SIDE = 20_000.0   # ~0.012% of ~1700pt notional
DEFAULT_SPREAD_TICKS = 1.0         # assume 1-tick effective spread cost
DEFAULT_SLIPPAGE_TICKS = 1.0       # assume 1 tick adverse slippage per side
N_BOOT = 10_000
SEED = 20261212


def block_bootstrap_da(df: pd.DataFrame, n_boot: int = N_BOOT,
                       seed: int = SEED) -> dict:
    """95% CI for DA by resampling whole trading dates (cluster bootstrap)."""
    rng = np.random.default_rng(seed)
    days = df["local_date"].unique()
    groups = {d: g for d, g in df.groupby("local_date")}
    stats = []
    for _ in range(n_boot):
        pick = rng.choice(days, size=len(days), replace=True)
        samp = pd.concat([groups[d] for d in pick])
        dirn = samp[~samp["flat"].astype(bool)]
        if len(dirn) == 0:
            continue
        stats.append(dirn["final_correct"].mean())
    stats = np.asarray(stats)
    return {
        "point": float(df.loc[~df["flat"].astype(bool), "final_correct"].mean()),
        "ci95": [float(np.percentile(stats, 2.5)),
                 float(np.percentile(stats, 97.5))],
        "n_days": int(len(days)),
        "n_boot": int(len(stats)),
    }


def execution_block(df: pd.DataFrame, covered: pd.DataFrame) -> dict:
    """Simulated per-contract economics on covered decisions only."""
    pts = covered["price_move"].astype(float)          # index points, signed by target? no: raw move
    # Directional P&L: sign(prediction) * price_move in points
    pnl_pts = covered["final_prediction"].astype(float) * pts
    gross_vnd = pnl_pts * POINT_VALUE_VND

    cost_per_trade_vnd = (
        2 * DEFAULT_COMMISSION_VND_PER_SIDE
        + 2 * DEFAULT_SLIPPAGE_TICKS * TICK_SIZE * POINT_VALUE_VND
        + DEFAULT_SPREAD_TICKS * TICK_SIZE * POINT_VALUE_VND
    )
    net_vnd = gross_vnd - cost_per_trade_vnd

    # cumulative P&L in decision-time order for drawdown / Sharpe
    cov_sorted = covered.assign(net=net_vnd.values, gross=gross_vnd.values)
    cov_sorted = cov_sorted.sort_values("decision_time_utc")
    eq = cov_sorted["net"].cumsum()
    peak = eq.cummax()
    max_dd = float((peak - eq).max()) if len(eq) else 0.0
    rets = cov_sorted["net"].to_numpy()
    sharpe = float(rets.mean() / rets.std() * np.sqrt(len(rets))) if rets.std() > 0 else 0.0
    wins = rets[rets > 0]
    losses = -rets[rets < 0]
    profit_factor = float(wins.sum() / losses.sum()) if losses.sum() > 0 else None

    return {
        "assumptions": {
            "point_value_vnd": POINT_VALUE_VND,
            "tick_size": TICK_SIZE,
            "commission_vnd_per_side": DEFAULT_COMMISSION_VND_PER_SIDE,
            "spread_ticks": DEFAULT_SPREAD_TICKS,
            "slippage_ticks_per_side": DEFAULT_SLIPPAGE_TICKS,
            "cost_per_trade_vnd": cost_per_trade_vnd,
            "note": "trade-price simulation; no queue priority, market impact, "
                    "liquidity or position-sizing model; NOT live-fill validation",
        },
        "n_trades": int(len(covered)),
        "gross_pnl_vnd": float(gross_vnd.sum()),
        "net_pnl_vnd": float(net_vnd.sum()),
        "avg_net_per_trade_vnd": float(net_vnd.mean()),
        "win_rate_net": float((rets > 0).mean()),
        "max_drawdown_vnd": max_dd,
        "sharpe_per_trade_annualized_note": "per-trade Sharpe scaled by sqrt(n); "
                                             "not annualized (irregular spacing)",
        "sharpe_stat": sharpe,
        "profit_factor": profit_factor,
        "turnover_contracts": int(len(covered)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args()

    ledger_path = Path(args.ledger).resolve()
    df = pd.read_csv(ledger_path)
    df["local_date"] = pd.to_datetime(df["local_time"]).dt.date.astype(str)
    df["month"] = pd.to_datetime(df["decision_time_utc"], utc=True).dt.to_period("M").astype(str)

    summary_path = ledger_path.with_name(
        ledger_path.stem.replace("LEDGER", "SUMMARY") + ".csv")
    eligible_decisions = None
    if summary_path.exists():
        summ = pd.read_csv(summary_path)
        cov_col = [c for c in summ.columns if "coverage" in c]
        if cov_col:
            eligible_decisions = int(round(
                (df["final_prediction"] != 0).sum() /
                (float(summ[cov_col[-1]].iloc[-1]) / 100.0)))
    covered = df[df["final_prediction"] != 0].copy()
    dir_cov = covered[~covered["flat"].astype(bool)]
    dir_all = df[~df["flat"].astype(bool)]

    selective_da = float(dir_cov["final_correct"].mean())
    coverage = len(covered) / (eligible_decisions or len(df))
    unfiltered_da = float((dir_all["model_dir"] == dir_all["target_direction"]).mean())  # 100%-coverage operating point

    ci = block_bootstrap_da(dir_cov)

    monthly = []
    for m, g in covered.groupby("month"):
        gd = g[~g["flat"].astype(bool)]
        monthly.append({
            "month": m,
            "covered": int(len(g)),
            "directional": int(len(gd)),
            "da_pct": float(100 * gd["final_correct"].mean()) if len(gd) else None,
        })

    side = {}
    for name, g in dir_cov.groupby(dir_cov["final_prediction"]):
        side[str(int(name))] = {
            "n": int(len(g)),
            "da_pct": float(100 * g["final_correct"].mean()),
        }
    flat_n = int(covered["flat"].astype(bool).sum())
    flat_correct = int(covered.loc[covered["flat"].astype(bool), "correct"].sum())

    majority = dir_all["target_direction"].value_counts(normalize=True).max()

    out = {
        "ledger": str(ledger_path.relative_to(ROOT)),
        "selective": {
            "conditional_da_pct": 100 * selective_da,
            "coverage_pct": 100 * coverage,
            "covered": int(len(covered)),
            "eligible_decisions": int(eligible_decisions or len(df)),
            "directional": int(len(dir_cov)),
            "correct": int(dir_cov["final_correct"].sum()),
            "flat_covered": flat_n,
            "flat_covered_correct": flat_correct,
            "up_down_breakdown_pct": side,
        },
        "full_coverage_operating_point": {
            "unfiltered_da_pct": 100 * unfiltered_da,
            "directional": int(len(dir_all)),
        },
        "statistics": {
            "da_ci95_block_bootstrap_by_date": ci,
            "n_trading_days": int(df["local_date"].nunique()),
            "majority_class_baseline_pct": 100 * float(majority),
            "random_baseline_pct": 50.0,
        },
        "monthly": monthly,
        "execution_simulation": execution_block(df, covered),
    }

    out_dir = Path(args.out_dir)
    tag = ledger_path.stem.replace("ONE_SECOND_TARGETED_CAUSAL_", "").replace("_LEDGER", "")
    json_path = out_dir / f"{tag}_EVIDENCE_AUDIT.json"
    json_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    md = [
        f"# {tag} Evidence Audit",
        "",
        f"Ledger: `{out['ledger']}` — recomputed from committed predictions; no retraining.",
        "",
        "## Selective operating point",
        f"- Conditional DA: **{out['selective']['conditional_da_pct']:.2f}%** "
        f"({out['selective']['correct']}/{out['selective']['directional']} directional)",
        f"- Coverage: **{out['selective']['coverage_pct']:.2f}%** "
        f"({out['selective']['covered']}/{out['selective']['eligible_decisions']} eligible decisions)",
        f"- 95% CI (block bootstrap over {ci['n_days']} trading dates): "
        f"**[{100*ci['ci95'][0]:.2f}%, {100*ci['ci95'][1]:.2f}%]**",
        f"- Baselines: majority-class {out['statistics']['majority_class_baseline_pct']:.2f}%, "
        f"random 50.00%",
        f"- Full-coverage (unfiltered) DA: {out['full_coverage_operating_point']['unfiltered_da_pct']:.2f}%",
        "",
        "## Execution simulation (NOT live-fill validation)",
        f"- Trades: {out['execution_simulation']['n_trades']}, "
        f"gross P&L {out['execution_simulation']['gross_pnl_vnd']:,.0f} VND, "
        f"net P&L {out['execution_simulation']['net_pnl_vnd']:,.0f} VND "
        f"(cost/trade {out['execution_simulation']['assumptions']['cost_per_trade_vnd']:,.0f} VND)",
        f"- Max drawdown {out['execution_simulation']['max_drawdown_vnd']:,.0f} VND, "
        f"profit factor {out['execution_simulation']['profit_factor']}",
        "",
        "## Monthly breakdown",
        "| month | covered | directional | DA % |",
        "|-------|---------|-------------|------|",
    ]
    for m in monthly:
        md.append(f"| {m['month']} | {m['covered']} | {m['directional']} | "
                  f"{m['da_pct'] if m['da_pct'] is not None else 'N/A'} |")
    (out_dir / f"{tag}_EVIDENCE_AUDIT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(json_path), "md": str(out_dir / f"{tag}_EVIDENCE_AUDIT.md")}))


if __name__ == "__main__":
    main()
