"""Bar-level horizon modes — predict next-k 5m bars direction.

Different approach from run_horizon_v15.py (tick-microstructure +
engine-signal decisions only): here EVERY completed 5m bar is a sample,
labels are close-to-close over k bars (k = horizon/300s), and features
are pure bar context (no tick matching). ~10x more training rows.

Usage: HORIZON_S=300 python scripts/run_mode_bars.py   (k=1)
       HORIZON_S=900 python scripts/run_mode_bars.py   (k=3)
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import (
    HistGradientBoostingClassifier, RandomForestClassifier,
    ExtraTreesClassifier,
)
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import TimeSeriesSplit

from lightgbm import LGBMClassifier
from xgboost import XGBClassifier

from reverse.data.loader import load_primary_5m

HORIZON_S = float(os.environ.get("HORIZON_S", "300"))
K_BARS = int(round(HORIZON_S / 300.0))
if abs(K_BARS * 300.0 - HORIZON_S) > 1e-9:
    raise SystemExit(f"HORIZON_S={HORIZON_S} is not a multiple of 300s")
OUT = f"BAR{int(HORIZON_S)}"
RNG = 42


def make_models():
    return {
        "lgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05,
                               num_leaves=31, min_child_samples=20,
                               subsample=0.8, colsample_bytree=0.8,
                               random_state=RNG, verbose=-1),
        "xgb": XGBClassifier(n_estimators=300, learning_rate=0.05,
                             max_depth=6, subsample=0.8,
                             colsample_bytree=0.8, random_state=RNG,
                             eval_metric="logloss"),
        "hgb": HistGradientBoostingClassifier(
            max_iter=300, max_depth=6, learning_rate=0.05,
            min_samples_leaf=10, l2_regularization=0.1, random_state=RNG),
        "rf": RandomForestClassifier(n_estimators=300, max_depth=15,
                                     min_samples_split=10, min_samples_leaf=5,
                                     max_features="sqrt", random_state=RNG,
                                     n_jobs=-1),
        "lr": LogisticRegression(max_iter=2000, C=0.1, penalty="l2",
                                 random_state=RNG),
    }


def build_frame():
    bars = load_primary_5m().sort_values("timestamp").reset_index(drop=True)
    ts = pd.to_datetime(bars["timestamp"], utc=True)
    o = bars["open"].astype(float)
    h = bars["high"].astype(float)
    l = bars["low"].astype(float)
    c = bars["close"].astype(float)
    v = bars["volume"].astype(float)
    ret = c / o - 1.0

    day_key = ts.dt.date
    day_high = h.groupby(day_key).cummax()
    day_low = l.groupby(day_key).cummin()

    # Engine internals (causal replicas of supertrend_volume_engine inputs)
    eng_base_score = c - o.shift(1)
    eng_base = np.sign(eng_base_score.replace([np.inf, -np.inf], np.nan).fillna(0.0))
    eng_base = np.where(eng_base == 0, np.sign(-ret.fillna(0.0)), eng_base)
    eng_base = pd.Series(eng_base, index=bars.index)
    sma20 = c.rolling(20, min_periods=1).mean()
    std20 = c.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    eng_bb_z = ((c - sma20) / std20).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    vmean20 = v.rolling(20, min_periods=2).mean()
    vstd20 = v.rolling(20, min_periods=2).std(ddof=1).replace(0.0, np.nan)
    eng_vol_z = ((v - vmean20) / vstd20).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    eng_trigger = ((eng_vol_z > 2.0) & (eng_bb_z.abs() > 2.0)).astype(float)
    eng_int16 = eng_base.rolling(16, min_periods=1).sum()
    eng_mom10 = eng_base.rolling(10, min_periods=1).mean()

    absret = ret.abs()
    feats = pd.DataFrame(index=bars.index)
    for n in (1, 2, 3, 6, 12, 24, 48):
        feats[f"mom{n}"] = c / c.shift(n) - 1.0
    for n in (5, 20, 60):
        feats[f"vol{n}"] = ret.rolling(n).std()
    for n in (3, 6, 12):
        net = (c - c.shift(n)).abs()
        path = absret.rolling(n, min_periods=1).sum()
        feats[f"er{n}"] = net / (path + 1e-12)
    feats["vol_of_vol"] = absret.rolling(20).std() / (absret.rolling(60).mean() + 1e-12)
    feats["rng"] = (h - l) / c
    feats["rng5"] = ((h - l) / c).rolling(5).mean()
    feats["pos"] = (c - l) / (h - l + 1e-12)
    feats["gap"] = o / c.shift(1) - 1.0
    feats["day_pos"] = (c - day_low) / (day_high - day_low + 1e-12)
    feats["vol_rel"] = v / (vmean20 + 1e-12)
    feats["vol_z"] = eng_vol_z
    feats["hour"] = ts.dt.hour + ts.dt.minute / 60.0
    feats["dow"] = ts.dt.dayofweek.astype(float)
    feats["is_morning"] = (ts.dt.hour < 11).astype(float)
    feats["is_afternoon"] = (ts.dt.hour >= 13).astype(float)
    feats["eng_base"] = eng_base
    feats["eng_bb_z"] = eng_bb_z
    feats["eng_trigger"] = eng_trigger
    feats["eng_int16"] = eng_int16
    feats["eng_mom10"] = eng_mom10

    df = pd.DataFrame({
        "bar_idx": np.arange(len(bars)),
        "decision_time": ts + pd.Timedelta(minutes=5),
        "year": ts.dt.year,
    })
    df = pd.concat([df, feats], axis=1)

    # Label: direction of close-to-close move k bars ahead
    fwd = c.shift(-K_BARS) / c - 1.0
    df["fwd_ret"] = fwd
    df["target_direction"] = np.sign(fwd).astype(float)
    df["flat"] = df["target_direction"] == 0
    return df.dropna(subset=["target_direction"]).reset_index(drop=True)


def main():
    print("=" * 70)
    print(f"Bar-level mode: horizon={HORIZON_S}s = {K_BARS} bar(s) ahead")
    print("=" * 70)
    df = build_frame()
    oos = df["year"] >= 2020
    df = df[oos].reset_index(drop=True)
    print(f"Bars OOS>=2020: {len(df):,}")

    t_train_end = pd.Timestamp("2026-07-01", tz="UTC")
    t_val_end = pd.Timestamp("2026-09-01", tz="UTC")
    EMB = K_BARS  # purge k bars at each boundary (label spans k bars)
    decision = df["decision_time"]

    def split_mask(df_in, lo, hi):
        return (decision >= lo) & (decision < hi)

    embargo = (
        (decision - t_train_end).abs() <= pd.Timedelta(minutes=5 * EMB)
    ) | (
        (decision - t_val_end).abs() <= pd.Timedelta(minutes=5 * EMB)
    )
    df = df[~embargo].copy()
    train_sel = df[decision < t_train_end]
    val_sel = df[(decision >= t_train_end) & (decision < t_val_end)]
    test_sel = df[decision >= t_val_end]
    alltrain = df[decision < t_val_end]
    print(f"train={len(train_sel):,} val={len(val_sel):,} test={len(test_sel):,}")

    feat_cols = [c for c in df.columns if c.startswith(
        ("mom", "vol", "er", "rng", "pos", "gap", "day_pos", "hour",
         "dow", "is_", "eng_"))]
    feat_cols = [c for c in feat_cols if c != "vol_z" or True]
    # 'vol_z' duplicated name avoided: eng_vol_z kept via eng_ prefix; drop bare vol_z
    feat_cols = [c for c in feat_cols if c != "vol_z"]

    def fit_predict(tr_df, ev_df):
        Xtr = tr_df[feat_cols].fillna(0).to_numpy(float)
        ytr = (tr_df["target_direction"] == 1).astype(int).to_numpy()
        keep = ~tr_df["flat"].to_numpy(bool)
        Xd, yd = Xtr[keep], ytr[keep]
        scaler = StandardScaler().fit(Xd)
        models = make_models()
        for name, m in models.items():
            Xin = scaler.transform(Xd) if name == "lr" else Xd
            m.fit(Xin, yd)
        Xev = ev_df[feat_cols].fillna(0).to_numpy(float)
        probs = []
        for name, m in models.items():
            Xin = scaler.transform(Xev) if name == "lr" else Xev
            probs.append(m.predict_proba(Xin)[:, 1])
        p = np.mean(probs, axis=0)
        return p

    print("\nTraining on train split...")
    pv = fit_predict(train_sel, val_sel)
    val = val_sel.copy()
    val["p_dir"] = pv
    val["model_dir"] = np.where(pv >= 0.5, 1, -1)
    val["conf"] = np.maximum(pv, 1 - pv)

    print("Strategy search on validation...")
    elig_val = len(val_sel)
    elig_test = len(test_sel)

    def eval_conf(df_in, thr, elig):
        m = df_in["conf"] >= thr
        sub = df_in[m & ~df_in["flat"]]
        if len(sub) == 0:
            return None
        da = 100 * (sub["model_dir"] == sub["target_direction"]).mean()
        cov = m.sum() / elig
        return da, cov, int(m.sum())

    rows = []
    for t in np.arange(0.30, 0.90, 0.01):
        r = eval_conf(val, t, elig_val)
        if r:
            rows.append({"thr": t, "da": r[0], "coverage": r[1], "n": r[2]})
    sdf = pd.DataFrame(rows)
    valid = sdf[(sdf.da >= 63.0) & (sdf.coverage >= 0.40)]
    if len(valid):
        best = valid.loc[valid.coverage.idxmax()]
    else:
        v2 = sdf[sdf.coverage >= 0.40]
        best = v2.loc[v2.da.idxmax()] if len(v2) else sdf.loc[sdf.coverage.idxmax()]
    thr = float(best["thr"])
    print(f"BEST VAL: thr={thr:.2f} DA={best['da']:.2f}% cov={best['coverage']:.2%}")

    print("\nRetraining on all pre-test data...")
    pt = fit_predict(alltrain, test_sel)
    test = test_sel.copy()
    test["p_dir"] = pt
    test["model_dir"] = np.where(pt >= 0.5, 1, -1)
    test["conf"] = np.maximum(pt, 1 - pt)

    mask = test["conf"] >= thr
    sub = test[mask & ~test["flat"]]
    da = 100 * (sub["model_dir"] == sub["target_direction"]).mean() if len(sub) else float("nan")
    cov = mask.sum() / elig_test
    dall = test[~test["flat"]]
    da_all = 100 * (dall["model_dir"] == dall["target_direction"]).mean()

    print("\n" + "=" * 70)
    print(f"TEST RESULTS horizon={HORIZON_S}s ({K_BARS} bars)")
    print("=" * 70)
    print(f"Strategy: conf>={thr:.2f}")
    print(f"Conditional DA:  {da:.2f}%")
    print(f"Coverage:        {cov:.2%}  ({int(mask.sum()):,}/{elig_test:,} bars)")
    print(f"Unfiltered DA:   {da_all:.2f}%")

    outdir = Path("test_data/reports")
    outdir.mkdir(parents=True, exist_ok=True)
    sdf.to_csv(outdir / f"{OUT}_VAL_STRATEGIES.csv", index=False)
    test.to_csv(outdir / f"{OUT}_LEDGER.csv", index=False)
    pd.DataFrame([{
        "metric": f"bar_horizon_{HORIZON_S}s",
        "horizon_s": HORIZON_S, "k_bars": K_BARS,
        "val_thr": thr, "val_da_pct": best["da"],
        "val_coverage_pct": best["coverage"] * 100,
        "test_conditional_da_pct": da,
        "test_coverage_pct": cov * 100,
        "unfiltered_da_pct": da_all,
    }]).to_csv(outdir / f"{OUT}_SUMMARY.csv", index=False)
    print(f"Saved to {outdir}")


if __name__ == "__main__":
    main()
