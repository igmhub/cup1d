#!/bin/bash
# emcee chains of the ForestFlow mpg_central forecasts with quadratic HCD and
# metal amplitudes: DR1 (task 0) and DR1 + hires (task 1), each from its
# minimizer result in $SCRATCH/forecasts_sq (run the minimizers first, on the
# login node). Debug QOS (30 min): continue with a larger --n_steps if needed
# (the emcee_chain.h5 backend is extended). Submit from the cup1d repository:
#   sbatch configs/forecasts/run_forecast_chains.sh
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J fc_chain
#SBATCH -o logs/fc_chain.%A_%a.out
#SBATCH --array=0-1

source $HOME/miniconda3/bin/activate lace
configs=(DESIY1_QMLE3_mpgcen_forest_mpg_gp_sq DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp)
N_STEPS=${N_STEPS:-5000}
name=${configs[$SLURM_ARRAY_TASK_ID]}
echo "Job started at: $(date), configuration $name"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    configs/forecasts/$name.yaml --stage sample --path_out $SCRATCH/forecasts_sq --n_steps $N_STEPS

echo "Job finished at: $(date)"
