#!/bin/bash
# DR1-only lace_mpg chain on the base3 model (2026-12-21): minimizer and smoke test on the login node.
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
L=$SCRATCH/baseline_mocks
~/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py configs/hires/hires_lacempg_igm4_metals1_rmarg_dr1only.yaml --stage minimize --path_out $SCRATCH/out_DESI_DR1 > $L/min_lacempg_dr1.log 2>&1
echo "minimize exit $?"
C=$(grep -o "results in .*" $L/min_lacempg_dr1.log | tail -1 | sed 's/results in //'); echo "chain folder: $C"
~/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py --stage sample --results $C --numerical_backend jax --test > $L/smoke_lacempg_dr1.log 2>&1
echo "smoke exit $?"
