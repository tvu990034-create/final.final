"""Mode 1s — VN30F1M 1-second directional prediction.

Canonical v15 pipeline, label horizon = 1s, default strategy selection
(val DA>=63, cov>=40) -> test 70.02% DA / 56.19% coverage.
Artifacts: test_data/reports/HORIZON1_*.csv
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "1"

from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
