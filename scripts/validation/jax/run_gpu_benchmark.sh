#!/bin/bash
# JAX benchmark (GPU_BENCHMARK_PLAN.md steps 1-4) on one Perlmutter A100, or on a CPU node (step 6).
# Env: $SCRATCH/envs/lace_jax (clone of the lace env + pip "jax[cuda12]" numpyro; the packages stay the
# editable installs of the CFS checkouts). pip's JAX brings its own CUDA: no cudatoolkit module (NERSC docs).
# Submit from cup1d:
#   GPU: sbatch scripts/validation/jax/run_gpu_benchmark.sh
#   CPU: sbatch -A desi -C cpu --gpus=0 -c 256 --export=ALL,DEVICE=cpu scripts/validation/jax/run_gpu_benchmark.sh
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -J jax_bench
#SBATCH -o logs/jax_bench.%j.out

DEVICE=${DEVICE:-gpu}
PY=${PY:-$SCRATCH/envs/lace_jax/bin/python}
OUT=$SCRATCH/jax_benchmark/$DEVICE
mkdir -p $OUT
export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
if [ "$DEVICE" = cpu ]; then
    export JAX_PLATFORMS=cpu OMP_NUM_THREADS=126 T10_BATCHES="8 64 512 2048"
else
    export T10_BATCHES="8 64 512 2048 8192"
fi
echo "Job started at: $(date), device $DEVICE, cup1d $(git --no-optional-locks describe --always --dirty), host $(hostname)"
$PY -c "import jax, jaxlib; print('jax', jax.__version__, 'jaxlib', jaxlib.__version__, jax.devices())"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv 2>/dev/null
set -x
$PY -m pytest -q tests/test_jax_likelihood.py
$PY scripts/validation/jax/t10_mock_check.py $OUT/t10_mock_check.json
$PY scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify
$PY scripts/validation/jax/t10_validation.py $OUT/perf.json performance
$PY scripts/validation/jax/t7_minimizer_benchmark.py $OUT/t7.json
$PY scripts/validation/jax/t10_validation.py $OUT/emcee.json emcee
set +x
echo "Job finished at: $(date)"
