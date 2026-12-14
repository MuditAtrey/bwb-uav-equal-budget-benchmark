#!/bin/bash
# Wall shear stress on the wing patch of every solved RANS case, sampled to postProcessing/wingSurf/<t>/wing.vtk
cd "$(dirname "$0")/.."
for c in cases/*/a*_L7 cases/*/a*_L7h20; do
  grep -q SOLVED "$c/run.log" || { echo "skip $c"; continue; }
  if [ -n "$(find "$c/postProcessing/wingSurf" -name wing.vtk 2>/dev/null)" ]; then echo "have $c"; continue; fi
  cp sepcheck/surfDict "$c/system/surfDict_sep"
  (cd "$c" && openfoam -c "mpirun -np 6 --oversubscribe nice -n 10 simpleFoam -parallel -postProcess -latestTime -dict system/surfDict_sep > log.sep 2>&1; echo \$? > .rc_sep"; echo "$c rc=$(cat .rc_sep)")
done
