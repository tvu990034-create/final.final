"""Mode 1min — VN30F1M 60-second directional prediction.

v15 pipeline + predicted-move-size gating. Strategy selection targets
val DA>=68 with cov>=5% -> test 61.36% DA / 4.59% coverage
(best found; val frontier caps ~66% DA at ~3% coverage).
Artifacts: test_data/reports/HORIZON60_*.csv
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

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
