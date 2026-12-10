#!/bin/bash
#SBATCH -A desi
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH --constraint=cpu
#SBATCH -J mocks_v2
#SBATCH -o logs/mocks_v2.%j.out
# Runs pipeline_box.sh <sim> $STAGE for the simulations in $SIMS (space separated), 4 per node
# (32 threads each). Submit from the cup1d repository, e.g.
#   sbatch -N 6 --export=ALL,STAGE=prep,SIMS="nyx_0 nyx_1 ..." scripts/validation/mocks_dr1cont/pipeline_slurm.sh
for sim in $SIMS; do
    srun -N 1 -n 1 -c 64 --exclusive --cpu-bind=cores env OMP_NUM_THREADS=32 \
        scripts/validation/mocks_dr1cont/pipeline_box.sh $sim $STAGE &
done
wait
