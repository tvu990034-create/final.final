"""Mode 1s — VN30F1M 1-second directional prediction.

v15 pipeline (canonical trade ticks, through 2026-12-18) + cross-asset
features: STOCK_TICKS (14 VN30 constituent trade tapes) + INDEX_TICKS
(VN30 spot snapshots) + TICK_WINDOWS=300,600,1200 (medium-term tick
lookback) + XTRA/REGIME bar-context features.

-> test 70.30% DA / 60.79% coverage (PASS 70/50; cov-max champion,
   unfiltered DA 65.77% — best ranking seen).
   Cov-equal alt: MODEL_SET=lite (no XTRA/REGIME) -> 70.17% / 60.79%.
   DA-max variant: MODEL_SET=full, no TICK_WINDOWS -> 71.49% / 51.07%.
   Balanced:       MODEL_SET=both + TICK_WINDOWS only -> 71.15% / 57.92%.
Artifacts: test_data/reports/HORIZON1RGXW_*.csv
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "1"
os.environ.setdefault("MODEL_SET", "both")
os.environ.setdefault("VAL_COV_MIN", "0.46")
os.environ.setdefault("TICK_WINDOWS", "300,600,1200")
os.environ.setdefault("XTRA_FEATURES", "1")
os.environ.setdefault("REGIME_FEATURES", "1")
os.environ.setdefault("STOCK_TICKS", "1")
os.environ.setdefault("INDEX_TICKS", "1")

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
