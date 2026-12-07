#!/bin/bash
# Stage 3: emcee chains of the linear-HCD (task 0) and the analytically
# marginalized (task 1) configurations, each from its own minimizer result
# (run the minimizers first, e.g. on the login node). Debug QOS (30 min): a
# short chain of N_STEPS steps; continue it with a larger --n_steps (the
# emcee_chain.h5 backend is extended). Submit from the cup1d repository:
#   sbatch scripts/validation/hcd_analytic_marg/run_chains.sh
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J hcd_chain
#SBATCH -o logs/hcd_chain.%A_%a.out
#SBATCH --array=0-1

source $HOME/miniconda3/bin/activate lace
here=scripts/validation/hcd_analytic_marg
root=${ROOT:-$SCRATCH/hcd_marg_validation_ext}  # _ext: with hull_extend (the first runs, without it, are in hcd_marg_validation)
names=(linear marg)
N_STEPS=${N_STEPS:-5000}
name=${names[$SLURM_ARRAY_TASK_ID]}
echo "Job started at: $(date), configuration $name"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    $here/hires_ff_hcd_$name.yaml --stage sample --path_out $root/$name --n_steps $N_STEPS

echo "Job finished at: $(date)"
