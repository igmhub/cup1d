#!/bin/bash
# Second batch (2026-12-20): mpg_neutrinos, mpg_running, mpg_curved, mpg_growth, nyx_avg and the DR1-only baseline;
# minimizers on the login node (3 at a time), then smoke tests of nyx_avg and DR1-only. Logs in $SCRATCH/baseline_mocks/.
cd /global/cfs/projectdirs/desi/users/jjchaves/packages/cup1d
export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4"
L=$SCRATCH/baseline_mocks
cfgs="configs/hires/hires_forestmpg7a_igm4_metals1_rmarg_dr1only.yaml"
for s in mpg_neutrinos mpg_running mpg_curved mpg_growth nyx_avg; do
  cfgs="$cfgs configs/mocks/$s/DESIY1_QMLE3__Karacayli2022_forest_mpg7a_base3.yaml"; done
printf "%s\n" $cfgs | xargs -P 3 -I{} sh -c 'case {} in *dr1only*) n=dr1only;; *) n=$(echo {} | sed "s#.*/\([^/]*\)/DESIY1.*#\1#");; esac; ~/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py {} --stage minimize --path_out $SCRATCH/out_DESI_DR1 > '$L'/min_$n.log 2>&1; echo "$n exit $?"'
for n in nyx_avg dr1only; do
  C=$(grep -o "results in .*" $L/min_$n.log | tail -1 | sed 's/results in //')
  ~/miniconda3/envs/lace/bin/python scripts/data/data_sampler.py --stage sample --results $C --numerical_backend jax --test > $L/smoke_$n.log 2>&1
  echo "smoke $n exit $?"
done
