#!/bin/bash
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J basecont_de
#SBATCH -o logs/basecont_de.%j.out
# Sampler test: emcee differential-evolution moves (mcmc.moves = de, pure DEMove) on the
# DR1 + hires forecast with the DR1 + hires best-fit contaminants as truth
# (..._sq_basecont.yaml). Reference: the stretch-move chain of the same
# configuration in $SCRATCH/forecasts_hcdtest/sq_basecont_DESIY1_QMLE3__Karacayli2022.
# Starts from a copy of that chain's minimizer result, in its own folder
# ($SCRATCH/forecasts_hcdtest/sq_basecont_depure_DESIY1_QMLE3__Karacayli2022/.../chain_1).
# Submit from the cup1d repository.
#   debug (default, 3500 steps):  sbatch configs/forecasts/run_basecont_de_chain.sh
#   production (continues it):    sbatch -q regular -t 06:00:00 --export=ALL,N_STEPS=30000 configs/forecasts/run_basecont_de_chain.sh
# (A first run, job 62919293 in sq_basecont_de_*, used 20% DESnookerMove, which is
# biased in emcee 3.1.6: kept as a superseded reference.)
# One writer per chain: check squeue first (the sampler also refuses a live lock).

source $HOME/miniconda3/bin/activate lace
results=$SCRATCH/forecasts_hcdtest/sq_basecont_depure_DESIY1_QMLE3__Karacayli2022/forecast_DESIY1_QMLE3__forecast_Karacayli2022/global_opt/forest_mpg_gp/chain_1
N_STEPS=${N_STEPS:-3500}
echo "Job started at: $(date), DE moves, $N_STEPS steps, $results"

time srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py scripts/data/data_sampler.py \
    --stage sample --results $results --moves de --n_steps $N_STEPS

echo "Job finished at: $(date)"
