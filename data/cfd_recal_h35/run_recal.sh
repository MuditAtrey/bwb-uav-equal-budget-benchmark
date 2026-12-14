#!/bin/bash
# Recalibration at 3.5 mm: Euler (native SU2, MPI) for the 20 fit designs, then the 12 held-out designs, two angles each.
# Two cases at a time (16 GB RAM), 3 MPI ranks each, low priority; memory watchdog started if not running. Resumable.
# usage: nohup ./run_recal.sh > launcher.log 2>&1 &
R=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone; O=$R/revision_runs/recal_h35; W=$R/revision_runs/cfd_overnight/watchdog.sh
pgrep -f cfd_overnight/watchdog.sh >/dev/null || (nohup $W >/dev/null 2>&1 &)
export DRONE_ROOT=$R SU2_CFD=$R/revision_runs/cfd_overnight/su2_mpi.sh SU2_NP=3 DESIGNS_JSON=$O/designs.json NITER=1500
NAMES=$(python3 -c "import json;g=json.load(open('$O/groups.json'));print(' '.join(g['fit']+g['oos']))")
for n in $NAMES; do
  while [ "$(jobs -r | wc -l)" -ge 2 ]; do sleep 20; done
  ( echo "$(date '+%F %T') start $n" >> $O/queue.log
    nice -n 15 $R/.venv/bin/python3 -I $R/revision_runs/results_v3/scripts/cfd_run_v3.py $n $O/${n}_h3.5 3.5 > $O/${n}_h3.5.log 2>&1
    echo "$(date '+%F %T') done $n rc=$?" >> $O/queue.log ) &
done
wait; echo "$(date '+%F %T') RECAL RUNS DONE" >> $O/queue.log
