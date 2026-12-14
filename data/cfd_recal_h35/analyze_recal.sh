#!/bin/bash
# After run_recal.sh: fit at 3.5 mm, re-rank, held-out check. Writes only inside recal_h35 (paper files untouched).
R=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone; O=$R/revision_runs/recal_h35; PY=$R/.venv/bin/python3
export CAL_DIR=$O/cfd_calibration OOS_DIR=$O/cfd_oos RUN_GLOB="$O/oos_*_h3.5/result.csv"; mkdir -p $CAL_DIR $OOS_DIR
cd $O && $PY b4_calibrate_h35.py $CAL_DIR && $PY b4b_rerank_fix_h35.py && echo FIT_OK
