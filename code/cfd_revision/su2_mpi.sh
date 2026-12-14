#!/bin/bash
# Native SU2 with MPI at low priority; process count from SU2_NP (default 2).
exec nice -n 15 /opt/homebrew/bin/mpirun -np "${SU2_NP:-2}" "$HOME/cfdtools/su2/bin/SU2_CFD" "$@"
