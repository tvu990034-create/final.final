"""Mode 1s — VN30F1M 1-second directional prediction.

v15 pipeline (canonical trade ticks only — OBI aux cadence is too
coarse for 1s labels) + cross-asset features: STOCK_TICKS (14 VN30
constituent trade tapes, 2026-03-25+) and INDEX_TICKS (VN30 spot
snapshots, 2026-03-25+). Both cover the full canonical+test era.

-> test 70.82% DA / 51.46% coverage (PASS 70/50 target).
   Runner-up: MODEL_SET=lite -> 70.01% / 57.04% (higher coverage).
Artifacts: test_data/reports/HORIZON1_*.csv
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "1"
os.environ.setdefault("STOCK_TICKS", "1")
os.environ.setdefault("INDEX_TICKS", "1")
os.environ.setdefault("EXTRA_SEEDS", "1")

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
