#!/bin/bash
# Single-box mock pipeline (as Sherwood, 2026-12-10), outputs under $ROOT (default $SCRATCH/mocks_v2):
#   pipeline_box.sh <sim> prep   1 IGM start (cosmology at the truth, mean flux of the simulation, no CV)
#                                2 cosmic-variance covariance (4000 realizations, 3 axes)
#                                3 rescale it to the DR1-contaminant mock (prepare_mocks.py)
#                                4 IGM truth with the CV covariance (4 nodes)
#   pipeline_box.sh <sim> fit    5 baseline minimizer, started at the truth (true cosmology and
#                                  contaminants, IGM truth): converges faster and lower than from the
#                                  fiducial point (cosmic_variance README)
#                                6 IGM-only fit (cosmology and contaminants at the truth), from 5
#   pipeline_box.sh <sim> cv     2 and 3 only, with the IGM start and truth of $IGM_ROOT (default
#                                  $ROOT; nyx_central, nyx_seed: $SCRATCH/igm_truth_ictc/mfsim/<sim>)
# No IC correction (default since 2026-12-10). Logs: $ROOT/logs/<sim>_<step>.log
sim=$1; stage=$2
ROOT=${ROOT:-$SCRATCH/mocks_v2}
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d
source $HOME/miniconda3/bin/activate lace
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-32}
base=configs/mocks/$sim/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp
IGM_ROOT=${IGM_ROOT:-$ROOT}
igm_start=$IGM_ROOT/igm_start/$sim/igm_truth.json
igm_truth=$IGM_ROOT/igm_truth/$sim/igm_truth.json
if [[ ! -f $igm_truth && -f $SCRATCH/igm_truth_ictc/mfsim/$sim/igm_truth.json ]]; then
    igm_start=$SCRATCH/igm_truth_ictc/mfsim/$sim/igm_truth.json; igm_truth=$igm_start
fi
cv=$ROOT/cv/${sim}_DESIY1_QMLE3__Karacayli2022.npz
cvd=$ROOT/cv_dr1cont/${sim}_DESIY1_QMLE3__Karacayli2022.npz
L="${sim}@DESIY1_QMLE3__${sim}@Karacayli2022"
mkdir -p $ROOT/logs $ROOT/cv $ROOT/cv_dr1cont
log() { echo "$sim $1 $(date +%T)"; }
if [[ $stage == cv ]]; then
    log 2; python scripts/validation/cosmic_variance/cv_covariance.py $base.yaml --igm_truth $igm_start --igm_nodes 4 --n_axes 3 --n_real 4000 --seed 2 --out $cv > $ROOT/logs/${sim}_2.log 2>&1 || exit 1
    log 3; MOCKS_ONLY=$sim CV_IN=$ROOT/cv CV_OUT=$ROOT/cv_dr1cont python scripts/validation/mocks_dr1cont/prepare_mocks.py > $ROOT/logs/${sim}_3.log 2>&1 || exit 1
elif [[ $stage == prep ]]; then
    log 1; python scripts/validation/cosmic_variance/igm_truth.py $base.yaml --nodes 4 --path_out $ROOT/igm_start/$sim > $ROOT/logs/${sim}_1.log 2>&1 || exit 1
    log 2; python scripts/validation/cosmic_variance/cv_covariance.py $base.yaml --igm_truth $ROOT/igm_start/$sim/igm_truth.json --igm_nodes 4 --n_axes 3 --n_real 4000 --seed 2 --out $cv > $ROOT/logs/${sim}_2.log 2>&1 || exit 1
    log 3; MOCKS_ONLY=$sim CV_IN=$ROOT/cv CV_OUT=$ROOT/cv_dr1cont python scripts/validation/mocks_dr1cont/prepare_mocks.py > $ROOT/logs/${sim}_3.log 2>&1 || exit 1
    log 4; python scripts/validation/cosmic_variance/igm_truth.py $base.yaml --nodes 4 --extra_cov $cv --path_out $ROOT/igm_truth/$sim > $ROOT/logs/${sim}_4.log 2>&1 || exit 1
elif [[ $stage == fit ]]; then
    log 5; python scripts/validation/cosmic_variance/refit_with_cv.py ${base}_dr1cont.yaml --extra_cov $cvd --igm_truth $igm_truth --igm_nodes 4 --path_out $ROOT/baseline/$sim > $ROOT/logs/${sim}_5.log 2>&1 || exit 1
    res=$(ls $ROOT/baseline/$sim/$L/global_opt/forest_mpg_gp/chain_*/minimizer_results.npy | tail -1)
    log 6; python scripts/validation/cosmic_variance/refit_with_cv.py ${base}_dr1cont.yaml --extra_cov $cvd --igm_truth $igm_truth --igm_nodes 4 --start_results $res --fix_cosmo --fix_cont --path_out $ROOT/igmonly/$sim > $ROOT/logs/${sim}_6.log 2>&1 || exit 1
fi
log done
