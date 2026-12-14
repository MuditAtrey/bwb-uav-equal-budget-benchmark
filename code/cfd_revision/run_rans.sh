#!/bin/bash
# Mesh and solve one OpenFOAM RANS case in parallel at low priority. usage: run_rans.sh CASEDIR NPROC [MESH_ONLY=0]
# OpenFOAM commands run through the `openfoam -c` launcher one step at a time; plain file handling stays in this shell
# (the launcher crashes on shell loops). Each step's status is appended to run.log.
set -u; C="$1"; N="$2"; MO="${3:-0}"; cd "$C" || exit 1
log() { echo "$(date '+%F %T') $*" >> run.log; }
of() { openfoam -c "nice -n 15 $1 > $2 2>&1; echo \$? > .rc"; rc=$(cat .rc 2>/dev/null || echo 99); log "$2 rc=$rc"; [ "$rc" = 0 ]; }
of "blockMesh" log.blockMesh || exit 2
of "surfaceFeatureExtract" log.surfaceFeatureExtract || exit 2
of "decomposePar -force" log.decomposePar0 || exit 2
of "mpirun -np $N --oversubscribe snappyHexMesh -parallel -overwrite" log.snappyHexMesh || exit 2
of "mpirun -np $N --oversubscribe checkMesh -parallel -constant" log.checkMesh || true
for d in processor*; do rm -rf "$d/0"; cp -r 0.orig "$d/0"; done
log "MESHED $(grep -h 'Layer mesh' log.snappyHexMesh | tail -1)"
[ "$MO" = 1 ] && exit 0
of "mpirun -np $N --oversubscribe potentialFoam -parallel -writep" log.potentialFoam || true
of "mpirun -np $N --oversubscribe simpleFoam -parallel" log.simpleFoam || { log SOLVE_FAILED; exit 3; }
log SOLVED
