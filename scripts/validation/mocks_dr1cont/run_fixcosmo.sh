#!/bin/bash
# Minimizer of a DR1-contaminant single-box mock with the cosmology held at the
# truth (refit_with_cv.py --fix_cosmo): its chi2 minus the free fit's chi2
# (run_minimizers.sh) says how significant the cosmology shift is.
# Submit from the cup1d repository: sbatch --export=ALL,SIM=nyx_central scripts/validation/mocks_dr1cont/run_fixcosmo.sh
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J mock_dr1cont_fixcosmo
#SBATCH -o logs/mock_dr1cont_fixcosmo.%j.out

source $HOME/miniconda3/bin/activate lace
export OMP_NUM_THREADS=64
sim=${SIM:?set SIM}
echo "Job started at: $(date), mock $sim"
time python scripts/validation/cosmic_variance/refit_with_cv.py \
    configs/mocks/$sim/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml \
    --extra_cov $SCRATCH/cv_covariance_v3_dr1cont/${sim}_DESIY1_QMLE3__Karacayli2022.npz \
    --igm_truth $SCRATCH/cv_igm_truth_mf/$sim/igm_truth.json \
    --path_out $SCRATCH/mocks_dr1cont_fixcosmo --fix_cosmo
echo "Job finished at: $(date)"
