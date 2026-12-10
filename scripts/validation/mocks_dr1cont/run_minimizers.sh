#!/bin/bash
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J mock_dr1cont_min
#SBATCH -o logs/mock_dr1cont_min.%A_%a.out
#SBATCH --array=0-4
# Minimizers of the simulation mocks with the DESI DR1 best-fit contaminants
# (DR1 + hires, forest_mpg_gp; configs/mocks/<sim>/*_dr1cont.yaml, made by
# make_configs.py; scripts/validation/mocks_dr1cont/README.md).
#   0 mpg_central, 1 mpg_seed: fixed-and-paired boxes, no cosmic variance;
#     data_sampler.py --stage minimize (contaminants start at the truth,
#     cosmology and IGM at the fiducial = mpg_central).
#   2 nyx_central, 3 nyx_seed, 4 accel2: single boxes, with the cosmic-variance
#     covariance rescaled to the contaminated mock (prepare_mocks.py,
#     $SCRATCH/cv_covariance_v3_dr1cont) and started at the truth (true
#     cosmology and contaminants, IGM of cv_igm_truth_mf), as the null mocks in
#     $SCRATCH/mocks_ff_cv3.
# Outputs: $SCRATCH/mocks_dr1cont/<data_label>/global_opt/forest_mpg_gp/chain_N.
# One task each (the minimizer runs on rank 0). Submit from the cup1d repository:
#   sbatch scripts/validation/mocks_dr1cont/run_minimizers.sh            (all five)
#   sbatch --array=2-4 scripts/validation/mocks_dr1cont/run_minimizers.sh (single boxes)
# Then the chains: configs/mocks/run_mock_chains.sh with the results of this run.

source $HOME/miniconda3/bin/activate lace
export OMP_NUM_THREADS=64
sims=(mpg_central mpg_seed nyx_central nyx_seed accel2)
sim=${sims[$SLURM_ARRAY_TASK_ID]}
config=configs/mocks/$sim/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml
out=$SCRATCH/mocks_dr1cont
echo "Job started at: $(date), mock $sim, $config"

if [[ $sim == mpg_* ]]; then
    time python scripts/data/data_sampler.py $config --stage minimize --path_out $out
else
    time python scripts/validation/cosmic_variance/refit_with_cv.py $config \
        --extra_cov $SCRATCH/cv_covariance_v3_dr1cont/${sim}_DESIY1_QMLE3__Karacayli2022.npz \
        --igm_truth $SCRATCH/cv_igm_truth_mf/$sim/igm_truth.json --path_out $out
fi

echo "Job finished at: $(date)"
