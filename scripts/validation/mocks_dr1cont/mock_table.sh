#!/bin/bash
# One minimizer of the mock table (scripts/validation/mocks_dr1cont/README.md, 2026-12-10):
#   mock_table.sh <sim> <res: none|accel2_r50_r25|accel2_r50_r25_samemf|sherwood_sph> <fit: base|igm> [dr1] [emulator: forest_mpg_gp (default) | lace_mpg]
# dr1: DESI DR1 only (no Karacayli 2022), with the DR1 block of the cosmic-variance covariance
# base: full baseline model (cosmology, IGM, contaminants free); igm: cosmology and contaminants
# at the truth, IGM free. Nyx and ACCEL2 mocks: IC correction on (default), their cosmic variance,
# start from the IC-corrected baseline minimum ($SCRATCH/mocks_dr1cont_ictc); MPG mocks: no cosmic
# variance, start at the truth (lace_mpg starts from the same forest_mpg_gp minimum / truth).
# Output: $SCRATCH/mock_table/<sim>_<res>_<fit>[_dr1][_<emulator> if not forest_mpg_gp](.log)
sim=$1; res=$2; fit=$3; set=${4:-}; emu=${5:-forest_mpg_gp}
if [[ $set == dr1 ]]; then data=DESIY1_QMLE3; else data=DESIY1_QMLE3__Karacayli2022; fi
cfg=configs/mocks/$sim/${data}_${emu}_dr1cont.yaml
out=$SCRATCH/mock_table/${sim}_${res}_${fit}${set:+_$set}; [[ $emu != forest_mpg_gp ]] && out=${out}_$emu
opts=""
[[ $res != none ]] && opts="$opts --emu_resolution_correction $res"
[[ $fit == igm ]] && opts="$opts --fix_cosmo --fix_cont"
if [[ $sim == mpg_* ]]; then
    opts="$opts --start_truth"
else
    L="${sim}@DESIY1_QMLE3__${sim}@Karacayli2022"
    opts="$opts --extra_cov $SCRATCH/cv_covariance_v3_dr1cont/${sim}_${data}.npz"
    opts="$opts --igm_truth $SCRATCH/igm_truth_ictc/mfsim/$sim/igm_truth.json --igm_nodes 4"
    opts="$opts --start_results $SCRATCH/mocks_dr1cont_ictc/$L/global_opt/forest_mpg_gp/chain_1/minimizer_results.npy"
fi
OMP_NUM_THREADS=8 python scripts/validation/cosmic_variance/refit_with_cv.py $cfg $opts --path_out $out > $out.log 2>&1
