#!/bin/bash
# Profile of one emcee step on an A100 (scripts/validation/jax/profile_gpu_step.py): compiled batch posterior by
# batch size (1-4096, medians of 7), 250-step DE chains at 512/1024/2048 walkers (no blobs) on mpg_central from
# its best fit.
#   sbatch scripts/validation/jax/run_gpu_profile.sh
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -J jax_prof
#SBATCH -o logs/jax_prof.%j.out

MIN=$SCRATCH/mocks_dr1cont/mpg_central@DESIY1_QMLE3__mpg_central@Karacayli2022/global_opt/forest_mpg_gp/chain_1/minimizer_results.npy
OUT=$SCRATCH/jax_benchmark/gpu_step_profile
mkdir -p $OUT
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
echo "Job started at: $(date), cup1d $(git --no-optional-locks describe --always --dirty), host $(hostname)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
srun -n 1 $HOME/miniconda3/envs/lace/bin/python scripts/validation/jax/profile_gpu_step.py $MIN $OUT/profile.json 250 \
    2>&1 | grep --line-buffered -v -i warn
echo "Job finished at: $(date)"
