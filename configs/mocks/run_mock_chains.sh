#!/bin/bash
# Debug sampling test of the ForestFlow mocks (DR1 and DR1 + hires), one array
# task per config; each continues from its minimizer result in $SCRATCH/mocks_ff.
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J mock_chain
#SBATCH -o logs/mock_chain.%A_%a.out
#SBATCH --array=0-9
source $HOME/miniconda3/bin/activate lace
sims=(mpg_central mpg_seed nyx_central nyx_seed accel2)
names=(DESIY1_QMLE3_forest_mpg_gp DESIY1_QMLE3__Karacayli2022_forest_mpg_gp)
sim=${sims[$((SLURM_ARRAY_TASK_ID % 5))]}
name=${names[$((SLURM_ARRAY_TASK_ID / 5))]}
N_STEPS=${N_STEPS:-5000}
echo "config configs/mocks/$sim/$name.yaml"
time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    configs/mocks/$sim/$name.yaml --stage sample --path_out $SCRATCH/mocks_ff --n_steps $N_STEPS
