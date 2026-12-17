"""Mode 10min — VN30F1M 600-second (10-minute) directional prediction.

v15 pipeline + LONG_FEATURES (horizon-scaled windows to 1200s) +
REGIME_FEATURES + pmag/reversal strategy space. Selection targets
val DA>=68 with cov>=5% -> test 55.03% DA / 5.10% coverage.
Artifacts: test_data/reports/HORIZON600LFRG_*.csv
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "600"
os.environ["LONG_FEATURES"] = "1"
os.environ["REGIME_FEATURES"] = "1"
os.environ["VAL_DA_MIN"] = "68"
os.environ["VAL_COV_MIN"] = "0.05"

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
