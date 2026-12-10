#!/bin/bash
# emcee chains (stretch move) of the DR1-contaminant mocks, DESI DR1 + hires,
# forest_mpg_gp, each started from its minimizer result in $SCRATCH/mocks_dr1cont
# (run_minimizers.sh; the configuration, including extra_cov_file for the
# single-box mocks, is the one recorded in the result). The chain is written
# next to the result; an existing emcee_chain.h5 is continued up to N_STEPS.
# Submit from the cup1d repository, one mock with --array=<i>:
#   debug:      sbatch -q debug -t 00:30:00 -J mock_dr1cont_dbg --export=ALL,N_STEPS=3500 --array=0 scripts/validation/mocks_dr1cont/run_chains.sh
#   production: sbatch --array=0-4 scripts/validation/mocks_dr1cont/run_chains.sh
# (4000 steps plus the figures exceed 30 min in debug: use 3500.)
# ROOT: results folder under $SCRATCH (default mocks_dr1cont; single boxes
# refitted from the DR1 + hires IGM truth: mocks_dr1cont_simtruth).
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J mock_dr1cont_chain
#SBATCH -o logs/mock_dr1cont_chain.%A_%a.out
#SBATCH --array=0-4

source $HOME/miniconda3/bin/activate lace
mocks=(mpg_central mpg_seed nyx_central nyx_seed accel2 sherwood)
N_STEPS=${N_STEPS:-30000}
sim=${mocks[$SLURM_ARRAY_TASK_ID]}
ROOT=${ROOT:-mocks_dr1cont}
results=$(ls -d $SCRATCH/$ROOT/*${sim}*/global_opt/forest_mpg_gp/chain_* 2>/dev/null | sort -V | tail -1)
if [[ ! -f $results/minimizer_results.npy ]]; then
    echo "no minimizer result for $sim under $SCRATCH/$ROOT"; exit 1
fi
echo "Job started at: $(date), mock $sim, results $results"
time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    --stage sample --results $results --n_steps $N_STEPS
echo "Job finished at: $(date)"
