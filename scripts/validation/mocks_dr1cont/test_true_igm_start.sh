#!/bin/bash
# Start-point test (2026-12-10): --start_truth with the simulation's own IGM histories
# (families outside the emulator hull refitted) on mpg_central, mpg_reio and nyx_central,
# with --fix_cosmo --fix_cont: prints the chi2 at the true IGM, the hull check and the refit.
# Outputs: $SCRATCH/igmstart_test/<sim>(.log)
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d; source $HOME/miniconda3/bin/activate lace
one() { sim=$1; extra=""
  [[ $sim == nyx_* ]] && extra="--extra_cov $SCRATCH/mocks_v3/cv_dr1cont/${sim}_DESIY1_QMLE3__Karacayli2022.npz"
  OMP_NUM_THREADS=10 python scripts/validation/cosmic_variance/refit_with_cv.py configs/mocks/$sim/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml \
    --start_truth --fix_cosmo --fix_cont $extra --path_out $SCRATCH/igmstart_test/$sim > $SCRATCH/igmstart_test/$sim.log 2>&1; }
export -f one
printf '%s\n' ${@:-mpg_central mpg_reio nyx_central} | xargs -P 3 -L 1 bash -c 'one $0'
for s in ${@:-mpg_central mpg_reio nyx_central}; do echo "== $s"; grep -h "start at\|hull\|refitted\|Minimizer done\|Traceback" $SCRATCH/igmstart_test/$s.log; done
