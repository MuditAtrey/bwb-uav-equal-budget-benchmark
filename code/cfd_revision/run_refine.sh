#!/bin/bash
# RANS mesh check: level 7 on a 0.20 m background (1.56 mm surface cells) at the cruise angle, top_turbo and top_AL.
B=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/cfd_overnight; cd $B; PY=$B/../../.venv/bin/python3
until grep -q "QUEUE DONE" queue.log; do sleep 60; done
for n in top_turbo top_AL; do
  a=$(python3 -c "import json;print(json.load(open('cases/$n/ref.json'))['alpha0'])"); c=cases/$n/a$(python3 -c "print(round($a*100))")_L7h20
  grep -q SOLVED $c/run.log 2>/dev/null && continue
  rm -rf $c; $PY rans_case.py cases/$n $c $a 7 6 1200 0.20 > /dev/null
  echo "$(date '+%F %T') start $c" >> queue.log; ./run_rans.sh $c 6 0; echo "$(date '+%F %T') end $c rc=$?" >> queue.log
done
echo "$(date '+%F %T') REFINE DONE" >> queue.log
