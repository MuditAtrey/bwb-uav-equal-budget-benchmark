#!/bin/bash
# Production RANS queue: level 7, 6 MPI ranks, 1200 iterations; cruise angle of every design first, then cruise + 2 deg.
B=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/cfd_overnight; cd $B
PY=$B/../../.venv/bin/python3
D="top_turbo top_AL top_adapt10 top_local10 top_local5"
for off in 0 2; do for n in $D; do
  a=$(python3 -c "import json;print(json.load(open('cases/$n/ref.json'))['alpha0']+$off)")
  c=cases/$n/a$(python3 -c "print(round(($a)*100))")_L7
  if grep -q SOLVED $c/run.log 2>/dev/null; then continue; fi
  rm -rf $c; $PY rans_case.py cases/$n $c $a 7 6 1200 > /dev/null
  echo "$(date '+%F %T') start $c" >> queue.log
  ./run_rans.sh $c 6 0; echo "$(date '+%F %T') end $c rc=$?" >> queue.log
  rm -rf $c/processor*/[1-9]*/uniform 2>/dev/null
done; done
echo "$(date '+%F %T') QUEUE DONE" >> queue.log
