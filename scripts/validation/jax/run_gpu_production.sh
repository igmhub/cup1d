#!/bin/bash
# Production emcee chain of a mock with the JAX backend on one A100 (walkers: mcmc.n_walkers / n_walkers_gpu), up to
# N_STEPS steps (stops earlier at steps/tau > 50), from the minimizer result of the NumPy production chain, copied into
# a parallel tree ($SCRATCH/mocks_dr1cont_jax/...) so the NumPy chain is never touched. Resubmitting continues the
# chain (mcmc.resume).
#   sbatch scripts/validation/jax/run_gpu_production.sh                  # mpg_central
#   sbatch --export=ALL,MOCK=<name> scripts/validation/jax/run_gpu_production.sh
#   sbatch --export=ALL,MOVES=de scripts/validation/jax/run_gpu_production.sh   # emcee DEMove, own tree (..._jax_de)
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -J jax_prod
#SBATCH -o logs/jax_prod.%j.out

MOCK=${MOCK:-mpg_central}
N_STEPS=${N_STEPS:-100000}
MOVES=${MOVES:-stretch}
SUB=${MOCK}@DESIY1_QMLE3__${MOCK}@Karacayli2022/global_opt/forest_mpg_gp/chain_1
SRC=$SCRATCH/mocks_dr1cont/$SUB
if [ "$MOVES" = stretch ]; then DST=$SCRATCH/mocks_dr1cont_jax/$SUB; else DST=$SCRATCH/mocks_dr1cont_jax_$MOVES/$SUB; fi
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
echo "Job started at: $(date), mock $MOCK, moves $MOVES, out $DST, cup1d $(git --no-optional-locks describe --always --dirty), host $(hostname)"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
mkdir -p $DST
[ -f $DST/minimizer_results.npy ] || cp $SRC/minimizer_results.npy $DST/
srun -n 1 $HOME/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py --stage sample \
    --results $DST/minimizer_results.npy --numerical_backend jax --n_steps $N_STEPS --moves $MOVES
echo "Job finished at: $(date)"
