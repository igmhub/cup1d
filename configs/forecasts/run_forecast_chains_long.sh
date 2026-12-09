#!/bin/bash
# emcee chains of the ForestFlow mpg_central forecasts with quadratic HCD and
# metal amplitudes: DR1 (task 0) and DR1 + hires (task 1), and lace_mpg on DR1
# (task 2, configuration DESIY1_QMLE3_mpgcen_lace_mpg_sq), each from its
# minimizer result in $SCRATCH/forecasts_sq (run the minimizers first, on the
# login node). An existing chain_1/emcee_chain.h5 is continued up to N_STEPS.
# The chains of job 62873315 started over the whole prior of the square
# amplitudes and were deleted (2026-12-08); new chains start with
# mcmc.init_max_sigma / init_region_prob. Submit from the cup1d repository:
#   check (debug QOS): sbatch -q debug -t 00:30:00 -J fc_chain_dbg --export=ALL,N_STEPS=4000 configs/forecasts/run_forecast_chains_long.sh
#   production:        sbatch configs/forecasts/run_forecast_chains_long.sh
# Pick tasks with --array (e.g. --array=2). Debug check of tasks 0-1: job
# 62897007 (2026-12-08), burn-in 1500 / 2000 steps, no transient.
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J fc_chain_long
#SBATCH -o logs/fc_chain_long.%A_%a.out
#SBATCH --array=0-2

source $HOME/miniconda3/bin/activate lace
configs=(DESIY1_QMLE3_mpgcen_forest_mpg_gp_sq DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp DESIY1_QMLE3_mpgcen_lace_mpg_sq)
N_STEPS=${N_STEPS:-30000}
name=${configs[$SLURM_ARRAY_TASK_ID]}
echo "Job started at: $(date), configuration $name"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    configs/forecasts/$name.yaml --stage sample --path_out $SCRATCH/forecasts_sq --n_steps $N_STEPS

echo "Job finished at: $(date)"
