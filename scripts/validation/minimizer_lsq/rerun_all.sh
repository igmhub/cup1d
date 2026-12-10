#!/bin/bash
# Least-squares rerun of every box of the current-setup Mock table (2026-12-10): for each box, from its
# best current minimum (--start results) and from the simulation's own IGM (--start true_igm), with the
# analysis rebuilt from that result file (same configuration and extra covariance). Login node.
# Usage: rerun_all.sh [box ...]   (default: all); outputs $SCRATCH/minimizer_lsq/all/<box>_<start>(.log)
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d; source $HOME/miniconda3/bin/activate lace
S=$SCRATCH; G='*/global_opt/forest_mpg_gp/chain_1/minimizer_results.npy'
declare -A R
for s in mpg_{0..29} mpg_central mpg_seed mpg_curved mpg_growth mpg_neutrinos mpg_running; do R[$s]=$S/mock_table/${s}_none_base; done
R[mpg_reio]=$S/minimizer_lsq/mpg_reio_true_igm_polish
for s in accel2 nyx_{0..13} nyx_central nyx_seed nyx_cgan_base nyx_cgan_val; do R[$s]=$S/mocks_v3/baseline/$s; done
unset 'R[nyx_3]'; R[nyx_3]=$S/mocks_v3/baseline/nyx_3_noic
R[sherwood]=$S/mocks_v2/baseline/sherwood
for b in l160_r25 l160_r50 l320_r50; do R[accel2_$b]=$S/accel2_frontier/fit_$b; done
OUT=$S/minimizer_lsq/all; mkdir -p $OUT
boxes=${@:-${!R[@]}}
for box in $boxes; do
  f=$(ls ${R[$box]}/$G 2>/dev/null | head -1); [[ -z $f ]] && { echo "$box: no result in ${R[$box]}"; continue; }
  for start in results true_igm; do echo "$box $start $f"; done
done > $OUT/tasks.txt
one() { box=$1; start=$2; f=$3
  OMP_NUM_THREADS=8 timeout 3600 python scripts/validation/minimizer_lsq/lsq_minimize.py --start $start --results $f \
    --path_out $OUT/${box}_$start > $OUT/${box}_$start.log 2>&1; }
export -f one; export OUT
xargs -P 4 -L 1 bash -c 'one $0 $1 $2' < $OUT/tasks.txt
