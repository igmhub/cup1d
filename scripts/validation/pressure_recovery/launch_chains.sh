#!/bin/bash
# Submit one emcee chain per best fit (shared GPU queue). usage: launch_chains.sh [CONFIG_NAME ...]  (default: all 18)
# A run whose folder already has a chain, or whose job is queued, is skipped: one writer per emcee_chain.h5.
cd "$(dirname "$0")/../../.." || exit 1
O=$SCRATCH/out_DESI_DR1/pressure_recovery L=$SCRATCH/pressure_recovery
queued=$(squeue -u "$USER" -h -o "%j")
names=("$@")
if [ ${#names[@]} -eq 0 ]; then
  for e in A_ratio B_u0 D_kfilt; do for r in DR1hires mpg_central mpg_seed mpg_reio nyx_average cgan_average; do names+=("$e/$r"); done; done
fi
for run in "${names[@]}"; do
  job=pr_${run/\//_}
  chain=$(ls -d "$O/$run"/chain_*/minimizer_results.npy 2>/dev/null | sort -V | tail -1); chain=${chain%/minimizer_results.npy}
  if [ -z "$chain" ]; then echo "$run: no best fit, skipped"; continue; fi
  if grep -qx "$job" <<< "$queued" || [ -e "$chain/emcee_chain.h5" ]; then echo "$run: chain exists or is queued, skipped"; continue; fi
  id=$(sbatch --parsable -J "$job" -t 00:45:00 scripts/data/launch_sampler_gpu.sh "$chain") && echo "$id $run $chain" | tee -a "$L/jobs.txt"
done
