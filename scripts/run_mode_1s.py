"""Mode 1s — VN30F1M 1-second directional prediction.

v15 pipeline (canonical trade ticks) + cross-asset features:
STOCK_TICKS (14 VN30 constituent trade tapes) + INDEX_TICKS (VN30
spot snapshots) + TICK_WINDOWS=300,600,1200 (medium-term tick
lookback). Test window extended to 2026-12-18 via tick-resampled
5m bars (Nov 27 -> Dec 18).

-> test 70.17% DA / 60.79% coverage (PASS 70/50; cov-max champion).
   Balanced variant: MODEL_SET=both -> 71.15% / 57.92%.
   DA-max variant:  MODEL_SET=full, no TICK_WINDOWS -> 71.49% / 51.07%.
Artifacts: test_data/reports/HORIZON1_*.csv
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "1"
os.environ.setdefault("MODEL_SET", "lite")
os.environ.setdefault("VAL_COV_MIN", "0.46")
os.environ.setdefault("TICK_WINDOWS", "300,600,1200")
os.environ.setdefault("STOCK_TICKS", "1")
os.environ.setdefault("INDEX_TICKS", "1")

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
