#!/bin/bash
# Minimizers of the base3 forecast and mocks on the login node (CPU JAX, 3 at a time), then one smoke test each
# for the forecast and nyx_central. Logs in $SCRATCH/baseline_mocks/.
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
L=$SCRATCH/baseline_mocks; mkdir -p $L
cfgs=""
for s in mpg_central mpg_seed mpg_reio nyx_central nyx_seed nyx_cgan_base nyx_cgan_val sherwood accel2; do
  cfgs="$cfgs configs/mocks/$s/DESIY1_QMLE3__Karacayli2022_forest_mpg7a_base3.yaml"; done
printf "%s\n" $cfgs | xargs -P 3 -I{} sh -c 'n=$(echo {} | sed "s#.*/\([^/]*\)/DESIY1.*#\1#"); ~/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py {} --stage minimize --path_out $SCRATCH/out_DESI_DR1 > '$L'/min_$n.log 2>&1; echo "$n exit $?"'
for n in forecasts nyx_central; do
  C=$(grep -o "results in .*" $L/min_$n.log | tail -1 | sed 's/results in //')
  ~/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py --stage sample --results $C --numerical_backend jax --test > $L/smoke_$n.log 2>&1
  echo "smoke $n exit $?"
done
