#!/bin/zsh
# CMA-ES on the 10 independent 1,000-design pools (one pool per seed, as turbo/adapt in indep_pool/)
cd /Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/results_v3/scripts
run() { DRONE_ROOT=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone NPROC=2 POOL_FILE=/Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/results_v3/indep_pool/pools/pool_seed{seed}.csv /Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/.venv/bin/python cmaes_arm.py /Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/results_v3/indep_pool/cmaes $1 $(($1+1)) >> /Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/results_v3/indep_pool/cmaes/log_$1.txt 2>&1; }
for s in 0 1 2 3 4; do run $s & done; wait
for s in 5 6 7 8 9; do run $s & done; wait
echo ALLDONE >> /Volumes/ExternalOS/Users/muditatrey/Documents/Codes/drone/revision_runs/results_v3/indep_pool/cmaes/log_done.txt
