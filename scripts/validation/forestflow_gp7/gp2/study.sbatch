#!/bin/bash
#SBATCH -A desi
#SBATCH -q debug
#SBATCH --constraint=cpu
#SBATCH -N 1
#SBATCH -t 00:30:00
#SBATCH -J arinyo_gp_opts
#SBATCH -o /pscratch/sd/j/jjchaves/ff_small_scales/gp2/slurm/%x.%j.out
# GP option study, 24 configurations in parallel (optimizer time limit 1150 s each), then report + figure
export JAX_PLATFORMS=cpu PYTHONUNBUFFERED=1
cd /pscratch/sd/j/jjchaves/ff_small_scales/gp2
run () {  # config, logical cpus
  OMP_NUM_THREADS=$(($2/2)) XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=$(($2/2))" \
    srun -n 1 -c $2 --cpu-bind=cores --exact ~/miniconda3/envs/lace/bin/python study.py $1 1150 > slurm/$1.log 2>&1 &
}
run Ap 64
for c in cur_joint A looc_0.5 looc_1.5 looc_2.5 loop_0.5 loop_1.5 loop_2.5; do run $c 8; done
for nu in 0.5 1.5 2.5; do for al in 1e-5 1e-4 1e-3 1e-2 1e-1; do run ml_${nu}_${al} 8; done; done
wait
~/miniconda3/envs/lace/bin/python report.py 2>&1 | grep -v -i warn
