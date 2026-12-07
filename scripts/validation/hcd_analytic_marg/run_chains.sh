#!/bin/bash
# Stage 3: emcee chains of the linear-HCD (task 0) and the analytically
# marginalized (task 1) configurations, each from its own minimizer result
# (run run_minimizers.sh first). Submit from the cup1d repository:
#   sbatch --dependency=afterok:<minimizer job> scripts/validation/hcd_analytic_marg/run_chains.sh
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J hcd_chain
#SBATCH -o logs/hcd_chain.%A_%a.out
#SBATCH --array=0-1

source $HOME/miniconda3/bin/activate lace
here=scripts/validation/hcd_analytic_marg
root=$SCRATCH/hcd_marg_validation
names=(linear marg)
name=${names[$SLURM_ARRAY_TASK_ID]}
echo "Job started at: $(date), configuration $name"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    $here/hires_ff_hcd_$name.yaml --stage sample --path_out $root/$name

echo "Job finished at: $(date)"
