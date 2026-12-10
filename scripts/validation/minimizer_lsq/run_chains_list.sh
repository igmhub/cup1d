#!/bin/bash
# Production emcee chains started from least-squares minima (2026-12-10). One line per chain in $LIST
# (default scripts/validation/minimizer_lsq/chains_production.txt): "<label> <folder with minimizer_results.npy>";
# the chain (emcee_chain.h5, sampler_results.npy, figures) is written in that folder, and an existing chain is
# continued up to N_STEPS. The configuration (including extra_cov_file) is the one recorded in the result.
# Submit from the cup1d repository: sbatch --array=0-<n-1> scripts/validation/minimizer_lsq/run_chains_list.sh
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J lsq_chain
#SBATCH -o logs/lsq_chain.%A_%a.out
source $HOME/miniconda3/bin/activate lace
LIST=${LIST:-scripts/validation/minimizer_lsq/chains_production.txt}
N_STEPS=${N_STEPS:-70000}
read -r label results < <(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" $LIST)
echo "Job started at: $(date), cup1d $(git describe --always --dirty), $label, results $results, N_STEPS $N_STEPS"
time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    --stage sample --results $results --n_steps $N_STEPS
echo "Job finished at: $(date)"
