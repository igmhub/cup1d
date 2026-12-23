#!/bin/bash
# Best fits (interior_minimum.py) of the recovery test on the login node (CPU JAX, 3 at a time); logs in $SCRATCH/pressure_recovery/.
# usage: run_minimizers.sh [CONFIG_NAME ...]    (default: all the configurations)
cd "$(dirname "$0")/../../.." || exit 1
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=true intra_op_parallelism_threads=8" L=$SCRATCH/pressure_recovery
mkdir -p "$L"
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  E="A_ratio B_u0 D_kfilt"
  for e in $E; do names+=("model_$e"); done
  for m in mpg_central mpg_seed mpg_reio nyx_average cgan_average; do for e in $E; do names+=("${e}_$m"); done; done
fi
printf "%s\n" "${names[@]}" | xargs -P 3 -I{} sh -c '~/miniconda3/envs/lace/bin/python scripts/validation/pressure_recovery/interior_minimum.py {} --starts 4 > $L/min_{}.log 2>&1; echo "{} exit $? $(date +%H:%M:%S)"'
