#!/bin/bash
cd "/c/Users/HAI VU/Downloads/reverse-1-second"
set -x
export VAL_DA_MIN=68 VAL_COV_MIN=0.10
HORIZON_S=1 python scripts/run_horizon_v15.py
HORIZON_S=5 python scripts/run_horizon_v15.py
HORIZON_S=15 REGIME_FEATURES=1 python scripts/run_horizon_v15.py
HORIZON_S=30 REGIME_FEATURES=1 python scripts/run_horizon_v15.py
HORIZON_S=60 python scripts/run_horizon_v15.py
HORIZON_S=300 LONG_FEATURES=1 python scripts/run_horizon_v15.py
HORIZON_S=900 LONG_FEATURES=1 REGIME_FEATURES=1 python scripts/run_horizon_v15.py
echo ALL_DONE
