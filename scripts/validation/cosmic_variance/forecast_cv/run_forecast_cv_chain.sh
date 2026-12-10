#!/bin/bash
# DR1 + hires forecast (DR1 contaminant truth) with the cosmic variance of nyx_central added:
# task 0 covariance x 1, task 1 x 4 (sigma doubled); make_forecast_cv.py writes the configs.
# Task 2: no cosmic variance, emulator error doubled (cov_factor.val_emu 2; config ..._emux2.yaml).
# Each starts from its minimizer result in $SCRATCH/forecasts_cv/x<scale> (run first, on the
# login node: data_sampler.py <config> --stage minimize --path_out ...). Submit from cup1d:
#   debug:      sbatch scripts/validation/cosmic_variance/forecast_cv/run_forecast_cv_chain.sh
#   production: sbatch -q regular -t 06:00:00 --export=ALL,N_STEPS=30000 scripts/validation/cosmic_variance/forecast_cv/run_forecast_cv_chain.sh
# One writer per chain: check squeue first.
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J fcst_cv
#SBATCH -o logs/fcst_cv.%A_%a.out
#SBATCH --array=0-1

source $HOME/miniconda3/bin/activate lace
scales=(x1 x4 emux2)
s=${scales[$SLURM_ARRAY_TASK_ID]}
N_STEPS=${N_STEPS:-3500}
results=$(ls -d $SCRATCH/forecasts_cv/$s/*/*/forest_mpg_gp/chain_* 2>/dev/null | sort -V | tail -1)
if [[ ! -f $results/minimizer_results.npy ]]; then
    echo "no minimizer result under $SCRATCH/forecasts_cv/$s"; exit 1
fi
echo "Job started at: $(date), case $s, results $results, $N_STEPS steps"
time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    --stage sample --results $results --n_steps $N_STEPS
echo "Job finished at: $(date)"
