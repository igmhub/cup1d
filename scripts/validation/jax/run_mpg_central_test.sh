#!/bin/bash
# emcee on the mpg_central mock (DR1 + hires, DR1 contaminants), 530 walkers, starting at its minimum:
# seconds per step of each backend on each node type. Each case writes a fresh chain into a copy of the
# minimizer result ($SCRATCH/jax_benchmark/mpg_central/<case>/chain_1), never into the production chain.
# Every log line is timestamped when printed (unbuffered Python, line-buffered grep): "Running MCMC" -> "thinning the stored chain" = sampling time.
#   GPU: sbatch scripts/validation/jax/run_mpg_central_test.sh
#   CPU: sbatch -A desi -C cpu --gpus=0 -c 256 -t 00:30:00 --export=ALL,DEVICE=cpu scripts/validation/jax/run_mpg_central_test.sh
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:20:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -J jax_mpgc
#SBATCH -o logs/jax_mpgc.%j.out

DEVICE=${DEVICE:-gpu}
N_STEPS=${N_STEPS:-1000}
JAXPY=$HOME/miniconda3/envs/lace/bin/python
MIN=$SCRATCH/mocks_dr1cont/mpg_central@DESIY1_QMLE3__mpg_central@Karacayli2022/global_opt/forest_mpg_gp/chain_1/minimizer_results.npy
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
echo "Job started at: $(date), device $DEVICE, cup1d $(git --no-optional-locks describe --always --dirty), host $(hostname)"

run_case() {  # name, python, launcher...
    local name=$1 py=$2; shift 2
    local dir=$SCRATCH/jax_benchmark/mpg_central/${DEVICE}_${name}/chain_1
    rm -rf $dir; mkdir -p $dir; cp $MIN $dir/
    echo "== case ${DEVICE}_${name} start $(date +%s.%N)"
    "$@" $py scripts/data/data_sampler.py --stage sample --results $dir/minimizer_results.npy \
        --numerical_backend ${name%%_*} --n_steps $N_STEPS --n_burn_in 0 2>&1 \
        | grep --line-buffered -v -i warn | while IFS= read -r line; do echo "$(date +%s.%N) $line"; done
    echo "== case ${DEVICE}_${name} end $(date +%s.%N)"
}

if [ "$DEVICE" = cpu ]; then
    export JAX_PLATFORMS=cpu
    OMP_NUM_THREADS=1 run_case numpy_mpi128 $HOME/miniconda3/envs/lace/bin/python srun -n 128 -c 2 --cpu-bind=cores
    OMP_NUM_THREADS=128 run_case jax_1task $JAXPY srun -n 1 -c 256
else
    run_case jax_1gpu $JAXPY srun -n 1
fi
echo "Job finished at: $(date)"
