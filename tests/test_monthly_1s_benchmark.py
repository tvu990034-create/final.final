from __future__ import annotations
import pandas as pd
from scripts.run_monthly_1s_benchmark import match_one_second

def ticks(times,prices):
    return pd.DataFrame({"timestamp":pd.to_datetime(times,utc=True,format="ISO8601"),"price":prices})

def decision():
    return pd.DataFrame({"entry_id":[1],"decision_time":pd.to_datetime(["2026-01-01T00:00:00Z"],utc=True),"prediction":[1]})

def test_entry_is_strictly_after_decision_and_exit_is_first_at_or_after_one_second():
    result=match_one_second(decision(),ticks(
        ["2026-01-01T00:00:00Z","2026-01-01T00:00:00.100Z","2026-01-01T00:00:01.101Z","2026-01-01T00:00:01.300Z"],
        [90.0,100.0,100.2,100.3]),1000)
    assert len(result)==1
    assert result.loc[0,"entry_price"]==100.0
    assert result.loc[0,"exit_price"]==100.2
    assert result.loc[0,"correct"]

def test_flat_target_is_included_and_scored_incorrect():
    result=match_one_second(decision(),ticks(
        ["2026-01-01T00:00:00.100Z","2026-01-01T00:00:01.200Z"],[100.0,100.0]),1000)
    assert len(result)==1 and result.loc[0,"flat"] and not result.loc[0,"correct"]

def test_missing_exit_is_uncovered_not_interpolated():
    result=match_one_second(decision(),ticks(["2026-01-01T00:00:00.100Z"],[100.0]),1000)
    assert result.empty

def test_tick_at_decision_timestamp_cannot_be_entry():
    result=match_one_second(decision(),ticks(
        ["2026-01-01T00:00:00Z","2026-01-01T00:00:00.250Z","2026-01-01T00:00:01.250Z"],
        [90.0,100.0,99.0]),1000)
    assert len(result)==1 and result.loc[0,"entry_price"]==100.0
    assert result.loc[0,"target_direction"]==-1

def test_too_late_entry_or_exit_is_uncovered():
    result=match_one_second(decision(),ticks(
        ["2026-01-01T00:00:02Z","2026-01-01T00:00:03Z"],[100.0,101.0]),1000)
    assert result.empty
