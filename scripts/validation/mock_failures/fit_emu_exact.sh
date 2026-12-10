#!/bin/bash
# Least-squares fits of emulator-exact MPG mocks (simulation P1D replaced by the full-GP P1D at the box's own
# inputs, no smoothing), from the simulation's own IGM and from the truth with mpg_central's IGM (2026-12-10).
# Outputs: $SCRATCH/mock_failures/emu_exact/fit_<box>_<start>(.log)
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d; source $HOME/miniconda3/bin/activate lace
E=$SCRATCH/mock_failures/emu_exact
for box in ${@:-mpg_0 mpg_7 mpg_13 mpg_14 mpg_18 mpg_24 mpg_central}; do for start in true_igm wrong_truth; do echo $box $start; done; done > $E/tasks.txt
one() { OMP_NUM_THREADS=8 timeout 3600 python scripts/validation/minimizer_lsq/lsq_minimize.py \
  configs/mocks/$1/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml --start $2 \
  --mock_p1d_file $E/$1_fullgp_p1d.npz --path_out $E/fit_$1_$2 > $E/fit_$1_$2.log 2>&1; }
export -f one; export E
xargs -P 4 -L 1 bash -c 'one $0 $1' < $E/tasks.txt
