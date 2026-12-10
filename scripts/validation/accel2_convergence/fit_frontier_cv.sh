#!/bin/bash
# Least-squares refits of the ACCEL2 frontier mocks with their cosmic-variance covariance (2026-12-10;
# frontier_cv.py), from the minimum without it (--cube_from, the best of the least-squares reruns) and from the
# simulation's own IGM; then the MLE errors of each. Outputs: $SCRATCH/accel2_frontier/fitcv_<box>_<start>(.log)
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d; source $HOME/miniconda3/bin/activate lace
F=$SCRATCH/accel2_frontier; A=$SCRATCH/minimizer_lsq/all
one() { box=$1; start=$2; cfg=configs/mocks/accel2_frontier/${box}_DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml
  opt="--start true_igm"
  [[ $start == prev ]] && opt="--cube_from $3"
  OMP_NUM_THREADS=8 python scripts/validation/minimizer_lsq/lsq_minimize.py $cfg $opt \
    --extra_cov $F/cv_${box}_DESIY1_QMLE3__Karacayli2022.npz --path_out $F/fitcv_${box}_$start > $F/fitcv_${box}_$start.log 2>&1
  python scripts/validation/minimizer_lsq/add_errors.py $(ls $F/fitcv_${box}_$start/*/global_opt/forest_mpg_gp/chain_*/minimizer_results.npy | tail -1) >> $F/fitcv_${box}_$start.log 2>&1; }
export -f one; export F A
printf '%s\n' "l160_r25 prev $A/accel2_l160_r25_results/minimizer_results.npy" "l160_r25 true_igm" \
  "l320_r50 prev $A/accel2_l320_r50_true_igm/minimizer_results.npy" "l320_r50 true_igm" | xargs -P 4 -L 1 bash -c 'one $0 $1 $2'
for f in $F/fitcv_*.log; do echo "$f: $(grep -E 'least squares done' $f | cut -c1-60) $(grep -E '  final' $f)"; done
