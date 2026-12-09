#!/bin/bash
# emcee chain of the DR1 + hires baseline (configs/hires/hires_forestflow.yaml:
# forest_mpg_gp, square HCD and metal amplitudes, extended hull), started from
# the minimizer result of 2026-12-08 in $SCRATCH/baseline_20261208 (chi2 791.70).
# An existing emcee_chain.h5 is continued up to N_STEPS. Submit from the cup1d
# repository:
#   check (debug QOS): sbatch -q debug -t 00:30:00 -J base_chain_dbg --export=ALL,N_STEPS=3500 configs/hires/run_baseline_chain.sh
#   production:        sbatch configs/hires/run_baseline_chain.sh
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 08:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J base_chain
#SBATCH -o logs/base_chain.%j.out

source $HOME/miniconda3/bin/activate lace
N_STEPS=${N_STEPS:-40000}
RESULTS=${RESULTS:-$SCRATCH/baseline_20261208/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_1}
echo "Job started at: $(date), results $RESULTS"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    --stage sample --results $RESULTS --n_steps $N_STEPS

echo "Job finished at: $(date)"
