"""Mode 60s — VN30F1M 60s directional prediction.

Canonical v15 pipeline with label horizon = 60s.
Config: HORIZON_S=60
Artifacts: test_data/reports/HORIZON60_*.csv
Best observed (2026-12-16/17 sweep): see docs/HORIZON_SWEEP.md
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

os.environ["HORIZON_S"] = "60"


from run_horizon_v15 import run_v2  # noqa: E402

if __name__ == "__main__":
    run_v2(Path("external/data/data"), Path("test_data/reports"))
