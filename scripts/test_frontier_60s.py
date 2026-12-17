"""Offline test-set frontier for HORIZON60 strategies (in-sample on test).

Replays every strategy name from HORIZON60_VAL_STRATEGIES.csv against the
champion ledger's test rows, replicating make_mask() from run_horizon_v15.py.
"""
import numpy as np
import pandas as pd

LEDGER = "test_data/reports/HORIZON60_LEDGER.csv"
VALCSV = "test_data/reports/HORIZON60_VAL_STRATEGIES.csv"
T_TRAIN_END = pd.Timestamp("2026-07-01", tz="UTC")
T_VAL_END = pd.Timestamp("2026-09-01", tz="UTC")
EMBARGO = pd.Timedelta(seconds=70)
ELIG_TEST = 2942

df = pd.read_csv(LEDGER)
df["decision_time_utc"] = pd.to_datetime(df["decision_time_utc"], utc=True)
df = df[~((df.decision_time_utc - T_TRAIN_END).abs() < EMBARGO)
        & ~((df.decision_time_utc - T_VAL_END).abs() < EMBARGO)].copy()
train_sel = df[df.decision_time_utc < T_TRAIN_END]
test = df[df.decision_time_utc >= T_VAL_END].copy()
print(f"test rows={len(test)}  elig_test={ELIG_TEST}")

vol_med = float(np.nanmedian(train_sel["w120_vol_bps"]))
engcv_med = float(np.nanmedian(train_sel["eng_int16"].abs()))
tps_med = float(np.nanmedian(train_sel["w120_tps"]))
ret120_med = float(np.nanmedian(train_sel["w120_ret_bps"].abs()))


def make_mask(d, name):
    flip = name.startswith("inv")
    if flip:
        name = name[3:]
    if name.startswith("pmag"):
        head, ts = name.split("_")
        q = float(head.replace("pmag", "").replace("dir", "").replace("ag", ""))
        t = float(ts)
        if head.startswith("pmagag"):
            m = ((d["meta_conf"] >= t) & (d["model_agree"] >= 0.8)
                 & (d["pmag_bps"] >= q))
        else:
            base = d["conf_dir"] if "dir" in head else d["meta_conf"]
            m = (base >= t) & (d["pmag_bps"] >= q)
    elif name.startswith("invretm_") or name.startswith("retm_"):
        t = float(name.split("_")[-1])
        m = (d["meta_conf"] >= t) & (d["w120_ret_bps"].abs() >= ret120_med)
    elif name.startswith("invret_") or name.startswith("ret_"):
        t = float(name.split("_")[-1])
        m = (d["conf_dir"] >= t) & (d["w120_ret_bps"].abs() >= ret120_med)
    elif name.startswith("tri2_"):
        t = float(name.split("_")[-1])
        m = ((d["meta_conf"] >= t) & (d["engine_agree"] == 1)
             & (d["pmag_bps"] >= 2.0))
    elif name.startswith("tri_"):
        t = float(name.split("_")[-1])
        m = ((d["meta_conf"] >= t) & (d["model_agree"] >= 0.8)
             & (d["pmag_bps"] >= 2.0))
    else:
        t = float(name.split("_")[-1])
        if name.startswith("meta_agree"):
            k = float(name.split("_")[1].replace("agree", ""))
            m = (d["meta_conf"] >= t) & (d["model_agree"] >= k)
        elif name.startswith("meta_engcv_or"):
            m = (((d["meta_conf"] >= t) | (d["engine_agree"] == 1))
                 & (d["eng_int16"].abs() >= engcv_med))
        elif name.startswith("meta_engcv"):
            m = (d["meta_conf"] >= t) & (d["eng_int16"].abs() >= engcv_med)
        elif name.startswith("meta_lengcv"):
            m = (d["meta_conf"] >= t) & (d["eng_int16"].abs() < engcv_med)
        elif name.startswith("meta_hact"):
            m = (d["meta_conf"] >= t) & (d["w120_tps"] >= tps_med)
        elif name.startswith("meta_lact"):
            m = (d["meta_conf"] >= t) & (d["w120_tps"] < tps_med)
        elif name.startswith("meta_eng_or"):
            m = (d["meta_conf"] >= t) | (d["engine_agree"] == 1)
        elif name.startswith("meta_eng_and"):
            m = (d["meta_conf"] >= t) & (d["engine_agree"] == 1)
        elif name.startswith("meta_dir"):
            m = (d["meta_conf"] >= t) & (d["conf_dir"] >= t)
        elif name.startswith("meta_morn"):
            m = (d["meta_conf"] >= t) & (d["is_morning"] == 1)
        elif name.startswith("meta_aft"):
            m = (d["meta_conf"] >= t) & (d["is_afternoon"] == 1)
        elif name.startswith("meta_hvol"):
            m = (d["meta_conf"] >= t) & (d["w120_vol_bps"] >= vol_med)
        elif name.startswith("meta_lvol"):
            m = (d["meta_conf"] >= t) & (d["w120_vol_bps"] < vol_med)
        elif name.startswith("comb"):
            w = float(name.split("_")[0].replace("comb", ""))
            c = w * d["meta_conf"] + (1 - w) * d["conf_dir"]
            m = c >= t
        elif name.startswith("dir_"):
            m = d["conf_dir"] >= t
        elif name.startswith(("rmeta", "rdir", "rcomb", "rcombo")):
            f = float(name.split("_")[1])
            if name.startswith("rmeta"):
                sc = d["meta_conf"]
            elif name.startswith("rdir"):
                sc = d["conf_dir"]
            elif name.startswith("rcombo"):
                sc = 0.7 * d["meta_conf"] + 0.3 * d["conf_dir"]
            else:
                sc = 0.5 * d["meta_conf"] + 0.5 * d["conf_dir"]
            m = sc >= sc.quantile(1 - f)
        elif name.startswith("meta_"):
            m = d["meta_conf"] >= t
        else:
            m = d["meta_conf"] >= 0.3
    return m, flip


names = pd.read_csv(VALCSV)["strategy"].tolist()
rows = []
for name in names:
    try:
        m, flip = make_mask(test, name)
    except Exception:
        continue
    sub = test[m]
    cov = len(sub) / ELIG_TEST
    ndir = sub[~sub["flat"].astype(bool)]
    if len(ndir) == 0:
        continue
    pred = ndir["model_dir"]
    if flip:
        pred = -pred
    da = 100.0 * (pred == ndir["target_direction"]).mean()
    rows.append({"strategy": name, "da": da, "coverage": cov,
                 "n_pred": len(sub), "n_dir": len(ndir)})

out = pd.DataFrame(rows)
out.to_csv("test_data/reports/HORIZON60_TEST_FRONTIER.csv", index=False)

# frontier: best DA at coverage bands
print("\n=== best test DA by coverage band (in-sample, optimistic) ===")
for lo, hi in [(0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.20),
               (0.20, 0.40), (0.40, 1.01)]:
    band = out[(out.coverage >= lo) & (out.coverage < hi)]
    if len(band):
        b = band.loc[band.da.idxmax()]
        print(f"cov [{lo:.0%},{hi:.0%}): {b.strategy}  DA={b.da:.2f}%  "
              f"cov={b.coverage:.2%}  n={int(b.n_pred)}")

# also: strategies with cov>=5% sorted by da
print("\n=== top by DA with cov>=5% ===")
print(out[out.coverage >= 0.05].sort_values("da", ascending=False).head(10).to_string())
