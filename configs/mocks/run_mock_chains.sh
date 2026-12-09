#!/bin/bash
# emcee chains of the simulation mocks on DESI DR1 + hires with forest_mpg_gp,
# each started from its minimizer result (the configuration, including
# extra_cov_file for the single-box mocks, is the one recorded in the result):
#   mpg_central, mpg_seed: $SCRATCH/mocks_ff_smooth (no cosmic variance needed,
#     fixed-and-paired boxes)
#   nyx_central, nyx_seed, accel2: ROOT_CV (default $SCRATCH/mocks_ff_cv3:
#     cosmic-variance covariance with 4000 realizations, minimizer started at
#     the truth; the debug checks of 2026-12-08 used mocks_ff_cv, 1000
#     realizations; scripts/validation/cosmic_variance/README.md)
# The chain is written next to the result; an existing emcee_chain.h5 is
# continued up to N_STEPS. Submit from the cup1d repository:
#   check (debug QOS): sbatch -q debug -t 00:30:00 -J mock_chain_dbg --export=ALL,N_STEPS=3500,ROOT_CV=mocks_ff_cv configs/mocks/run_mock_chains.sh
#   production:        sbatch configs/mocks/run_mock_chains.sh
# (A debug run of 4000 steps plus the figures exceeds 30 min: TIMEOUT although
# the chain is complete; use 3500 steps.)
# Pick mocks with --array (e.g. --array=0-1).
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J mock_chain
#SBATCH -o logs/mock_chain.%A_%a.out
#SBATCH --array=0-4

source $HOME/miniconda3/bin/activate lace
mocks=(mpg_central mpg_seed nyx_central nyx_seed accel2)
ROOT_CV=${ROOT_CV:-mocks_ff_cv3}
roots=(mocks_ff_smooth mocks_ff_smooth $ROOT_CV $ROOT_CV $ROOT_CV)
N_STEPS=${N_STEPS:-30000}
sim=${mocks[$SLURM_ARRAY_TASK_ID]}
results=$SCRATCH/${roots[$SLURM_ARRAY_TASK_ID]}/${sim}@DESIY1_QMLE3__${sim}@Karacayli2022/global_opt/forest_mpg_gp/chain_1
echo "Job started at: $(date), mock $sim, results $results"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    --stage sample --results $results --n_steps $N_STEPS

echo "Job finished at: $(date)"
