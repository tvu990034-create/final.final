"""Mode 1min — VN30F1M 60-second directional prediction.

v15 pipeline + AlgoTrade OBI matched-tick aux tape (2023-2025H1,
external/data/obi_ticks/) + era features + recency-weighted training
(halflife 180d). Requires obi_ticks extracted via
scripts/extract_obi_ticks.py from the pinned AlgoTrade OBI archive.

Strategy selection on validation -> test 61.48% DA / 9.59% coverage
(new champion operating point; prior trade-ticks-only champion was
62.00% DA / 5.27% coverage — see docs/EXPERIMENT_HISTORY.md).
Artifacts: test_data/reports/HORIZON60OE_*.csv
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "60"
os.environ.setdefault("VAL_DA_MIN", "68")
os.environ.setdefault("VAL_COV_MIN", "0.05")
os.environ.setdefault("SELECT", "cov")
os.environ.setdefault("EXTRA_SEEDS", "1")
os.environ.setdefault("SAMPLE_WEIGHT", "1")
os.environ.setdefault("OBI_TICKS", "1")
os.environ.setdefault("ERA_FEATURE", "1")
os.environ.setdefault("RECENCY_HALFLIFE_DAYS", "180")

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
