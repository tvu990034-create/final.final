from reverse.data.validator import overlap_report, validate_ohlcv


def test_ohlcv_validator_accepts_valid_one_second_fixture(bars):
    report = validate_ohlcv(bars)
    assert report["ok"]
    assert report["n"] == len(bars)
    assert report["invalid_timestamp_rows"] == 0
    assert report["nonfinite_numeric_rows"] == 0


def test_ohlcv_validator_rejects_negative_volume(bars):
    invalid = bars.copy()
    invalid.loc[invalid.index[0], "volume"] = -1
    report = validate_ohlcv(invalid)
    assert not report["ok"]
    assert report["negative_volume_rows"] == 1


def test_overlap_report_detects_shared_timestamps(bars):
    other = bars.iloc[-20:].copy()
    report = overlap_report(bars, other)
    assert report["overlap_n"] == 20
    assert report["independent_holdout"] is False
