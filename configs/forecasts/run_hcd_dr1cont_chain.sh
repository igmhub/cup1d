#!/bin/bash
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J hcd_dr1cont
#SBATCH -o logs/hcd_dr1cont.%A_%a.out
#SBATCH --array=0-1
# n_star bias with a realistic contaminant truth (scripts/validation/hcd_boundary):
# noiseless forecasts whose metal and HCD truth is the DESI DR1 best fit, fitted
# with the full model (square amplitudes), DR1 (task 0) and DR1 + hires (task 1);
# task 2: DR1 + hires with the DR1 + hires baseline best-fit contaminants as
# truth (sbatch --array=2 ...).
# Each starts from its minimizer result in $SCRATCH/forecasts_hcdtest/<tag>
# (run them first, on the login node). Submit from the cup1d repository.
#   debug (default, 3500 steps):  sbatch configs/forecasts/run_hcd_dr1cont_chain.sh
#   production (continues them):  sbatch -q regular -t 06:00:00 --export=ALL,N_STEPS=30000 configs/forecasts/run_hcd_dr1cont_chain.sh
# One writer per chain: check squeue first (the sampler also refuses a live lock).

source $HOME/miniconda3/bin/activate lace
configs=(DESIY1_QMLE3_mpgcen_forest_mpg_gp_sq_dr1cont DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_dr1cont
         DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_basecont)
outs=(sq_dr1cont_DESIY1_QMLE3 sq_dr1cont_DESIY1_QMLE3__Karacayli2022 sq_basecont_DESIY1_QMLE3__Karacayli2022)
name=${configs[$SLURM_ARRAY_TASK_ID]}
out=${outs[$SLURM_ARRAY_TASK_ID]}
N_STEPS=${N_STEPS:-3500}
echo "Job started at: $(date), configuration $name, $N_STEPS steps"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    configs/forecasts/$name.yaml --stage sample --path_out $SCRATCH/forecasts_hcdtest/$out --n_steps $N_STEPS

echo "Job finished at: $(date)"
