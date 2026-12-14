#!/bin/bash
# Fix 7: Euler mesh study (surface size 10, 5, 3.5 mm; 7 mm exists) on top_turbo and top_AL, native SU2 with MPI.
# Two cases at a time, 2 MPI ranks each, low priority. Resumable (cfd_run_v3.py skips finished cases).
R=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone; O=$R/revision_runs/cfd_overnight/euler_study; mkdir -p $O
export DRONE_ROOT=$R SU2_CFD=$R/revision_runs/cfd_overnight/su2_mpi.sh SU2_NP=2 DESIGNS_JSON=$R/revision_runs/results_v3/cfd/designs.json NITER=1500
Q="top_AL:7 top_turbo:10 top_AL:10 top_turbo:5 top_turbo:3.5 top_AL:3.5"
for q in $Q; do
  n=${q%%:*}; h=${q##*:}
  while [ "$(jobs -r | wc -l)" -ge 2 ]; do sleep 20; done
  ( echo "$(date '+%F %T') start $n h=$h" >> $O/queue.log
    nice -n 15 $R/.venv/bin/python3 -I $R/revision_runs/results_v3/scripts/cfd_run_v3.py $n $O/${n}_h$h $h > $O/${n}_h$h.log 2>&1
    echo "$(date '+%F %T') done $n h=$h rc=$?" >> $O/queue.log ) &
done
wait; echo "$(date '+%F %T') EULER STUDY DONE" >> $O/queue.log
