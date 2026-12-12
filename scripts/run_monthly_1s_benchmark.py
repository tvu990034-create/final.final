from __future__ import annotations
import argparse, hashlib, json, re
from pathlib import Path
import numpy as np
import pandas as pd
from reverse.data.loader import load_primary_5m

TICK_TZ = "Asia/Ho_Chi_Minh"
HORIZON_NS = 1_000_000_000
DEFAULT_DELAY_MS = 1000.0

def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""): h.update(chunk)
    return h.hexdigest()

def date_from_filename(path):
    m=re.search(r"(20\d{6})",path.name)
    return pd.to_datetime(m.group(1),format="%Y%m%d") if m else None

def discover_tick_files(root,start_local,end_local):
    files=sorted(p for p in root.rglob("*") if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")))
    files=[p for p in files if date_from_filename(p) is None or start_local.date()<=date_from_filename(p).date()<=end_local.date()]
    if not files: raise FileNotFoundError(f"no tick files found under {root}")
    return files

def read_tick_files(paths):
    frames=[]; manifest=[]; previous_last=None
    for path in paths:
        header=pd.read_csv(path,nrows=0)
        lookup={str(c).strip().casefold():c for c in header.columns}
        tc=next((lookup[k] for k in ("datetime","timestamp","date_time","time") if k in lookup),None)
        pc=next((lookup[k] for k in ("price","last","trade_price") if k in lookup),None)
        if tc is None or pc is None: raise ValueError(f"{path} lacks timestamp/price")
        raw=pd.read_csv(path,usecols=[tc,pc])
        parsed=pd.to_datetime(raw[tc],errors="coerce")
        if parsed.isna().any(): raise ValueError(f"{path} has invalid timestamps")
        ts=parsed.dt.tz_convert("UTC") if isinstance(parsed.dtype,pd.DatetimeTZDtype) else parsed.dt.tz_localize(TICK_TZ).dt.tz_convert("UTC")
        ts=ts.dt.as_unit("ns")
        prices=pd.to_numeric(raw[pc],errors="coerce").to_numpy(float)
        if not np.isfinite(prices).all() or (prices<=0).any(): raise ValueError(f"{path} has invalid prices")
        ns=ts.array.asi8
        if len(ns) and np.any(np.diff(ns)<0): raise ValueError(f"{path} source order is not monotonic; not sorting")
        if len(ns) and previous_last is not None and int(ns[0])<previous_last: raise ValueError(f"{path} overlaps prior file")
        if len(ns): previous_last=int(ns[-1])
        frames.append(pd.DataFrame({"timestamp":ts,"price":prices}))
        manifest.append({"file":path.name,"rows":len(raw),"bytes":path.stat().st_size,"sha256":sha256_file(path),
                         "first_tick_utc":ts.iloc[0].isoformat() if len(raw) else None,
                         "last_tick_utc":ts.iloc[-1].isoformat() if len(raw) else None})
    ticks=pd.concat(frames,ignore_index=True)
    if ticks.empty or not ticks.timestamp.is_monotonic_increasing: raise ValueError("tick archive is empty or non-monotonic")
    return ticks,manifest

def match_one_second(decisions,ticks,tolerance_ms=DEFAULT_DELAY_MS):
    """Match real trades only. Unmatched decisions remain in the caller's coverage denominator."""
    if tolerance_ms<0: raise ValueError("negative tolerance")
    if decisions.entry_id.duplicated().any() or not decisions.prediction.isin([-1,1]).all():
        raise ValueError("decision IDs must be unique and predictions hard UP/DOWN")
    tns=ticks.timestamp.array.as_unit("ns").asi8
    prices=ticks.price.to_numpy(float)
    if len(tns)==0 or np.any(np.diff(tns)<0): raise ValueError("ticks must be non-empty and monotonic")
    dns=decisions.decision_time.array.as_unit("ns").asi8
    entry=np.searchsorted(tns,dns,side="right")
    entry_ok=entry<len(tns)
    entry_delay=np.full(len(decisions),np.nan)
    candidates=np.flatnonzero(entry_ok)
    if len(candidates):
        entry_delay[candidates]=(tns[entry[candidates]]-dns[candidates])/1e6
        entry_ok[candidates]&=entry_delay[candidates]<=tolerance_ms
    exit_idx=np.full(len(decisions),-1,dtype=np.int64)
    exit_delay=np.full(len(decisions),np.nan)
    rows=np.flatnonzero(entry_ok)
    if len(rows):
        scheduled=tns[entry[rows]]+HORIZON_NS
        proposed=np.searchsorted(tns,scheduled,side="left")
        within=proposed<len(tns)
        good_rows,good_exit=rows[within],proposed[within]
        if len(good_rows):
            exit_delay[good_rows]=(tns[good_exit]-scheduled[within])/1e6
            valid=(exit_delay[good_rows]>=0)&(exit_delay[good_rows]<=tolerance_ms)&(good_exit>entry[good_rows])
            exit_idx[good_rows[valid]]=good_exit[valid]
    scored=exit_idx>=0
    rows=np.flatnonzero(scored)
    if not len(rows):
        return pd.DataFrame(columns=["entry_id","decision_time_utc","prediction","entry_tick_time_utc","entry_delay_ms","entry_price","scheduled_exit_utc","actual_holding_ms","exit_tick_time_utc","exit_delay_ms","exit_price","target_direction","flat","correct"])
    ei,xi=entry[rows],exit_idx[rows]
    ep,xp=prices[ei],prices[xi]
    target=np.sign(xp-ep).astype(np.int8)
    flat=target==0
    pred=decisions.prediction.to_numpy(np.int8)[rows]
    correct=(pred==target)&(~flat)
    dt=decisions.decision_time.iloc[rows].reset_index(drop=True)
    et=ticks.timestamp.iloc[ei].reset_index(drop=True)
    xt=ticks.timestamp.iloc[xi].reset_index(drop=True)
    return pd.DataFrame({
        "entry_id":decisions.entry_id.to_numpy()[rows],"decision_time_utc":dt.astype(str),"prediction":pred,
        "entry_tick_time_utc":et.astype(str),"entry_delay_ms":entry_delay[rows],"entry_price":ep,
        "scheduled_exit_utc":(et+pd.Timedelta(seconds=1)).astype(str),
        "actual_holding_ms":(xt.array.as_unit("ns").asi8-et.array.as_unit("ns").asi8)/1e6,
        "exit_tick_time_utc":xt.astype(str),"exit_delay_ms":exit_delay[rows],"exit_price":xp,
        "target_direction":target,"flat":flat,"correct":correct})

def cluster_ci(frame,n_resamples,seed):
    if frame.empty: return None
    groups=[g.correct.to_numpy(float) for _,g in frame.groupby("local_date",sort=True)]
    if len(groups)<2: return None
    rng=np.random.default_rng(seed); estimates=np.empty(n_resamples)
    for i in range(n_resamples):
        pick=rng.integers(0,len(groups),size=len(groups))
        estimates[i]=sum(groups[j].sum() for j in pick)/sum(len(groups[j]) for j in pick)
    return [float(np.quantile(estimates,.025)),float(np.quantile(estimates,.975))]

def aggregate(decisions,ledger,period,n_resamples):
    denom=decisions.groupby(period).size().rename("eligible_decisions")
    scored=ledger.groupby(period).agg(scored_1s=("correct","size"),correct=("correct","sum"),flat=("flat","sum"),scored_days=("local_date","nunique"))
    result=pd.concat([denom,scored],axis=1).fillna(0).reset_index()
    for c in ("eligible_decisions","scored_1s","correct","flat","scored_days"): result[c]=result[c].astype(int)
    result["uncovered"]=result.eligible_decisions-result.scored_1s
    result["coverage_pct"]=result.scored_1s/result.eligible_decisions*100
    result["da_pct_on_scored_subset"]=np.where(result.scored_1s>0,result.correct/result.scored_1s*100,np.nan)
    result["flat_pct_on_scored_subset"]=np.where(result.scored_1s>0,result.flat/result.scored_1s*100,np.nan)
    result["incorrect_including_flats"]=result.scored_1s-result.correct
    ci={}
    for value,g in ledger.groupby(period,sort=True):
        seed=20261212+int(str(value).replace("-",""))
        ci[str(value)]=cluster_ci(g,n_resamples,seed)
    result["ci_95_low_pct"]=[ci[str(v)][0]*100 if ci.get(str(v)) else np.nan for v in result[period]]
    result["ci_95_high_pct"]=[ci[str(v)][1]*100 if ci.get(str(v)) else np.nan for v in result[period]]
    result["status"]=np.where(result.scored_1s==0,"NO TICK MATCHES",
        np.where(result.scored_1s==result.eligible_decisions,"100% FULL-UNIVERSE COVERAGE","PARTIAL — DA IS MATCHED SUBSET ONLY"))
    return result

def compare_reference(current,path):
    ref=pd.read_csv(path)
    if "horizon" not in ref: raise ValueError("reference ledger missing horizon")
    ref=ref[ref.horizon.astype(str).eq("1s")].sort_values("entry_id").reset_index(drop=True)
    cur=current.sort_values("entry_id").reset_index(drop=True)
    if len(cur)!=len(ref): raise AssertionError(f"row-count mismatch: new={len(cur)} reference={len(ref)}")
    if not np.array_equal(cur.entry_id.to_numpy(),ref.entry_id.to_numpy()): raise AssertionError("matched entry IDs differ")
    for c in ("prediction","target_direction","flat","correct","entry_tick_time_utc","exit_tick_time_utc"):
        if not np.array_equal(cur[c].astype(str).to_numpy(),ref[c].astype(str).to_numpy()): raise AssertionError(f"reference mismatch: {c}")
    for c in ("entry_price","exit_price"):
        if not np.allclose(cur[c].to_numpy(float),ref[c].to_numpy(float),rtol=0,atol=1e-9): raise AssertionError(f"reference mismatch: {c}")
    return {"reference_rows":len(ref),"new_rows":len(cur),"entry_ids_equal":True,"predictions_targets_and_prices_equal":True}

def run(args):
    # Freeze the signal stream from the previously verified standalone 1s ledger.
    # This avoids silently changing predictions when stochastic ML estimators
    # are re-fit; this run rechecks the market-data matching and monthly metrics.
    bars=load_primary_5m()
    bar_ts=pd.to_datetime(bars.timestamp,errors="coerce",utc=True)
    if bar_ts.isna().any() or not bar_ts.is_monotonic_increasing:
        raise ValueError("invalid/non-monotonic source OHLCV timestamps")
    oos=bar_ts.dt.year.to_numpy()>=2024
    if not oos.any():
        raise RuntimeError("no 2024+ OOS decision universe")
    decision_time=bar_ts+pd.Timedelta(minutes=5)
    decisions=pd.DataFrame({
        "entry_id":np.flatnonzero(oos).astype(np.int64),
        "decision_time":decision_time[oos],
    })
    decisions["local_time"]=decisions.decision_time.dt.tz_convert("Asia/Ho_Chi_Minh")
    decisions["month"]=decisions.local_time.dt.strftime("%Y-%m")
    decisions["year"]=decisions.local_time.dt.strftime("%Y")

    if args.reference_ledger is None:
        raise ValueError("--reference-ledger is required; this report must use the frozen verified prediction stream")
    reference=pd.read_csv(args.reference_ledger)
    if "horizon" not in reference:
        raise ValueError("reference ledger is missing its horizon column")
    reference=reference[reference.horizon.astype(str).eq("1s")].copy()
    if reference.empty:
        raise ValueError("reference ledger contains no 1-second predictions")
    if reference.entry_id.duplicated().any():
        raise ValueError("reference ledger contains duplicate entry IDs")
    reference["entry_id"]=pd.to_numeric(reference.entry_id,errors="raise").astype(np.int64)
    reference["prediction"]=pd.to_numeric(reference.prediction,errors="raise").astype(np.int8)
    if not reference.prediction.isin([-1,1]).all():
        raise ValueError("frozen reference predictions must all be hard UP/DOWN")
    reference["decision_time_utc"]=pd.to_datetime(reference.decision_time_utc,utc=True,errors="raise")

    universe=decisions.set_index("entry_id")
    unknown=set(reference.entry_id.tolist()).difference(universe.index.tolist())
    if unknown:
        raise AssertionError(f"reference ledger contains {len(unknown)} decisions outside the OOS universe")
    expected_times=universe.loc[reference.entry_id.to_numpy(),"decision_time"].reset_index(drop=True)
    actual_times=reference.decision_time_utc.reset_index(drop=True)
    if not np.array_equal(expected_times.array.as_unit("ns").asi8,actual_times.array.as_unit("ns").asi8):
        raise AssertionError("reference decision timestamps do not match the source OHLCV decision clock")

    reference_decisions=reference[["entry_id","decision_time_utc","prediction"]].rename(
        columns={"decision_time_utc":"decision_time"}
    ).sort_values("entry_id").reset_index(drop=True)

    files=discover_tick_files(args.tick_path,decisions.local_time.min(),decisions.local_time.max())
    ticks,file_manifest=read_tick_files(files)
    ledger=match_one_second(reference_decisions,ticks,args.max_tick_delay_ms)
    if ledger.empty:
        raise RuntimeError("no valid 1-second matches for frozen reference predictions")
    ledger["decision_time_utc"]=pd.to_datetime(ledger.decision_time_utc,utc=True)
    ledger["local_time"]=ledger.decision_time_utc.dt.tz_convert("Asia/Ho_Chi_Minh")
    ledger["month"]=ledger.local_time.dt.strftime("%Y-%m")
    ledger["year"]=ledger.local_time.dt.strftime("%Y")
    ledger["local_date"]=ledger.local_time.dt.strftime("%Y-%m-%d")

    monthly=aggregate(decisions,ledger,"month",args.bootstrap_resamples)
    yearly=aggregate(decisions,ledger,"year",args.bootstrap_resamples)
    reference_check=compare_reference(ledger,args.reference_ledger)

    eligible,scored=len(decisions),len(ledger)
    correct,flat=int(ledger.correct.sum()),int(ledger.flat.sum())
    coverage=scored/eligible
    report={
        "title":"VN30F1M — frozen 1-second DA by month and year",
        "engine_id":"engine",
        "objective":"1-second DA only; no 5-minute DA is calculated",
        "signal_source":"frozen predictions from the previously verified standalone 1-second row-level ledger",
        "signal_retraining_this_run":False,
        "historical_engine_selection_period":"2023 only; the signal stream is not re-fit in this monthly audit",
        "coverage_definition":"valid real-trade entry and one-second exit / every source decision bar from 2024 onward",
        "coverage_target":1.0,
        "coverage_achieved":coverage,
        "coverage_target_met":coverage==1.0,
        "overall":{
            "eligible_decisions":eligible,
            "scored_1s":scored,
            "uncovered":eligible-scored,
            "correct":correct,
            "incorrect_including_flats":scored-correct,
            "flat":flat,
            "coverage_pct":coverage*100,
            "da_pct_on_scored_subset":correct/scored*100,
            "flat_pct_on_scored_subset":flat/scored*100,
        },
        "tick_data":{
            "source":"smtrading/VN30F1M_CSV",
            "revision":"5a2e583e8cfc7c8601e90678f56cc0a39fc52d46",
            "naive_timezone":TICK_TZ,
            "files_loaded":len(file_manifest),
            "rows_loaded":len(ticks),
            "first_tick_utc":ticks.timestamp.min().isoformat(),
            "last_tick_utc":ticks.timestamp.max().isoformat(),
            "files":file_manifest,
        },
        "matching":{
            "entry":"first trade strictly after decision time",
            "exit":"first trade at or after actual entry tick time + 1 second",
            "max_lookup_delay_ms":args.max_tick_delay_ms,
            "interpolation":False,
            "synthetic_prices":False,
        },
        "monthly":monthly.replace({np.nan:None}).to_dict("records"),
        "yearly":yearly.replace({np.nan:None}).to_dict("records"),
        "reference_ledger_check":reference_check,
        "limitations":[
            "This is a monthly/yearly re-evaluation of a frozen historical prediction stream, not a fresh engine refit.",
            "The original prediction source is retrospective and does not constitute prospective validation.",
            "DA is matched-subset DA while full-universe coverage is below 100%; unmatched rows remain uncovered.",
            "Group7 2021-2023 candidate is audited separately and is not mixed into canonical DA because timezone/roll rules are undocumented and quantity is incomplete.",
            "Primary OHLCV ends 2026-11-26; no engine decisions exist for later tick dates.",
            "Trade-price DA does not model bid/ask execution, queue priority, routing latency or fees.",
        ],
    }
    out=args.output_dir
    out.mkdir(parents=True,exist_ok=True)
    mp=out/"ONE_SECOND_DA_MONTHLY_LATEST.csv"
    yp=out/"ONE_SECOND_DA_YEARLY_LATEST.csv"
    lp=out/"ONE_SECOND_DA_LEDGER_LATEST.csv"
    jp=out/"ONE_SECOND_DA_MONTHLY_LATEST.json"
    dp=out/"ONE_SECOND_DA_MONTHLY_LATEST.md"
    monthly.to_csv(mp,index=False,float_format="%.6f")
    yearly.to_csv(yp,index=False,float_format="%.6f")
    ledger.to_csv(lp,index=False)
    jp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False)+"\n",encoding="utf-8")
    md=[
        "# VN30F1M — frozen 1-second DA by month",
        "",
        f"- Frozen reference predictions: {reference_check['reference_rows']:,}",
        f"- OOS decision universe: {eligible:,}; scored 1s: {scored:,}; uncovered: {eligible-scored:,}",
        f"- Full-universe coverage: **{coverage:.2%}** (100% gate: {'PASS' if coverage==1.0 else 'NOT MET'})",
        f"- DA on matched subset: **{correct/scored:.2%}**; flat targets counted incorrect",
        f"- Flat rate on matched subset: {flat/scored:.2%}",
        "- Signal stream: prior verified 1-second ledger; no model refit in this reaggregation.",
        "",
        "## Yearly",
        "",
        "| Year | Eligible | Scored | Uncovered | Coverage | Correct | Flat (wrong) | DA on matched subset | 95% daily-cluster CI |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for r in yearly.to_dict("records"):
        ci="—" if pd.isna(r["ci_95_low_pct"]) else f'[{r["ci_95_low_pct"]:.2f}%, {r["ci_95_high_pct"]:.2f}%]'
        da="N/A" if pd.isna(r["da_pct_on_scored_subset"]) else f'{r["da_pct_on_scored_subset"]:.2f}%'
        md.append(f'| {r["year"]} | {r["eligible_decisions"]:,} | {r["scored_1s"]:,} | {r["uncovered"]:,} | {r["coverage_pct"]:.2f}% | {r["correct"]:,} | {r["flat"]:,} | {da} | {ci} |')
    md += ["","## Monthly","","| Month | Eligible | Scored | Uncovered | Coverage | Correct | Flat (wrong) | DA on matched subset | 95% daily-cluster CI | Status |","|---|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for r in monthly.to_dict("records"):
        ci="—" if pd.isna(r["ci_95_low_pct"]) else f'[{r["ci_95_low_pct"]:.2f}%, {r["ci_95_high_pct"]:.2f}%]'
        da="N/A" if pd.isna(r["da_pct_on_scored_subset"]) else f'{r["da_pct_on_scored_subset"]:.2f}%'
        md.append(f'| {r["month"]} | {r["eligible_decisions"]:,} | {r["scored_1s"]:,} | {r["uncovered"]:,} | {r["coverage_pct"]:.2f}% | {r["correct"]:,} | {r["flat"]:,} | {da} | {ci} | {r["status"]} |')
    md += [
        "",
        "## Interpretation",
        "",
        "- DA uses frozen reference predictions on rows with both real entry and one-second exit ticks. Flat outcomes count incorrect.",
        "- Coverage denominator is every source OOS decision bar; missing dates and unmatched ticks stay uncovered.",
        "- Partial coverage means DA is matched-subset DA, not full-universe DA.",
        "- The row-level result is verified against the reference ledger and current raw tick data.",
        "",
        "## Reproducibility",
        "",
        f"- Reference rows re-matched: {reference_check['new_rows']:,}; exact decision/prediction/price/target/timestamp equality: PASS.",
        f"- DNSE tick revision: 5a2e583e8cfc7c8601e90678f56cc0a39fc52d46; files loaded: {len(file_manifest):,}; rows loaded: {len(ticks):,}.",
        f"- Row ledger: {lp.name}; machine report: {jp.name}.",
        "",
    ]
    dp.write_text("\n".join(md),encoding="utf-8")
    print(f"1s DA {correct/scored:.2%} on frozen matched subset; full-universe coverage {coverage:.2%}")
    print(f"Reference equality: {reference_check}")
    return report

def parse_args():
    p=argparse.ArgumentParser(description="Monthly/yearly VN30F1M 1-second DA benchmark.")
    p.add_argument("--tick-path",type=Path,required=True)
    p.add_argument("--output-dir",type=Path,default=Path("test_data/reports"))
    p.add_argument("--max-tick-delay-ms",type=float,default=DEFAULT_DELAY_MS)
    p.add_argument("--bootstrap-resamples",type=int,default=4000)
    p.add_argument("--reference-ledger",type=Path,required=True)
    return p.parse_args()

if __name__=="__main__":
    run(parse_args())
