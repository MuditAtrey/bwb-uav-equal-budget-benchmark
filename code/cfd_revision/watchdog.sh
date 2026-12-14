#!/bin/bash
# Pauses CFD processes when memory gets tight; resumes when it recovers; kills the largest CFD job if pressure lasts 10 min.
# macOS keeps swap allocated after pressure ends, so the trigger is free memory and swap GROWTH, not the swap total.
# Note: macOS pgrep has no -E flag; its patterns are already extended regular expressions.
LOG="$(dirname "$0")/watchdog.log"; PAT='SU2_CFD|simpleFoam|snappyHexMesh|potentialFoam|blockMesh|surfaceFeatureExtract|decomposePar|reconstructPar|cfd_run_v3|rans_case'
paused=0; since=0; prev=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}')
echo "$(date '+%F %T') START swap=${prev}M" >> "$LOG"
while true; do
  free=$(memory_pressure 2>/dev/null | awk -F': ' '/free percentage/{gsub("%","",$2);print $2}')
  swap=$(sysctl -n vm.swapusage | awk '{gsub("M","",$6); print int($6)}'); grow=$(( ${swap:-0} - ${prev:-0} )); prev=$swap
  pids=$(pgrep -f "$PAT" | tr '\n' ' ')
  if [ -n "$pids" ]; then
    if [ "$paused" = 0 ] && { [ "${free:-100}" -lt 18 ] || [ "$grow" -gt 250 ]; }; then
      kill -STOP $pids 2>/dev/null; paused=1; since=$(date +%s); echo "$(date '+%F %T') PAUSE free=${free}% swap=${swap}M grow=${grow}M" >> "$LOG"
    elif [ "$paused" = 1 ] && [ "${free:-0}" -gt 30 ]; then
      kill -CONT $pids 2>/dev/null; paused=0; echo "$(date '+%F %T') RESUME free=${free}% swap=${swap}M" >> "$LOG"
    elif [ "$paused" = 1 ] && [ $(( $(date +%s) - since )) -gt 600 ]; then
      big=$(ps -o pid=,rss= -p $(echo $pids | tr ' ' ',') | sort -k2 -rn | head -1 | awk '{print $1}')
      kill -KILL "$big" 2>/dev/null; kill -CONT $pids 2>/dev/null; paused=0
      echo "$(date '+%F %T') KILLED pid $big after 10 min of pressure free=${free}% swap=${swap}M" >> "$LOG"
    fi
  else paused=0; fi
  sleep 20
done
