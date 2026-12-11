#!/bin/bash
# emcee for one configuration (see scripts/data/HOWTO_baseline.md).
#
# Given a configuration (YAML relative to the cup1d repository, or variation
# name), the chain starts from the newest chain_N of that configuration with a
# minimizer result, below $PATH_OUT (default $SCRATCH/out_DESI_DR1); if there
# is none, the minimizer runs first (in a new chain_N) in the same job:
#
#   sbatch scripts/data/launch_sampler.sh configs/cm2026/cm2026_base_forestmpggp.yaml
#
# Given a chain_N folder (or its minimizer_results.npy), it samples that one:
#
#   sbatch scripts/data/launch_sampler.sh $SCRATCH/out_DESI_DR1/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N
#
# The chain is written to that chain_N folder. Short check on the debug queue
# first (writes to chain_N/sampler_test only):
#
#   sbatch -q debug -t 00:30:00 scripts/data/launch_sampler.sh <configuration or chain_N> --test
#
# Backend (2026-12-11 baseline): JAX in one task using the whole CPU node
# (182 ms per emcee step for the DR1+hires forest_mpg_gp baseline, vs 217 ms
# with NumPy on 128 MPI ranks; minimizer in seconds). Configurations that JAX
# does not support (other emulators or data) stop with the reason: run those
# with NumPy on 128 MPI ranks,
#
#   sbatch --export=ALL,BACKEND=numpy scripts/data/launch_sampler.sh <configuration or chain_N>
#
# On a GPU (30 ms per step, or less): scripts/data/launch_sampler_gpu.sh.
#
#SBATCH -A desi
# preempt: 2 h guaranteed, then the job can be stopped and is put back in the
# queue (--requeue); the chain continues from emcee_chain.h5 when it restarts
#SBATCH -q preempt
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J p1d_sam
#SBATCH -o logs/p1d_sam.%j.out
#SBATCH -e logs/p1d_sam.%j.err

echo "Job started at: $(date)"

mkdir -p logs

target=$1
shift  # remaining arguments (e.g. --test) go to data_sampler.py
if [ -z "$target" ]; then
    echo "usage: sbatch launch_sampler.sh <configuration, chain_N folder or minimizer_results.npy> [--test]"
    exit 1
fi

source $HOME/miniconda3/bin/activate lace

cup1d_dir=$(python -c "from cup1d.utils.utils import get_path_repo; print(get_path_repo('cup1d'))")
echo "cup1d $(git -C $cup1d_dir rev-parse --short HEAD) ($(git -C $cup1d_dir branch --show-current))"

if [ -d "$target" ] || [[ "$target" == *.npy ]] || [[ "$(basename "$target")" == chain_* ]]; then
    echo "Sampling from $target"
    input=(--results "$target")
else
    # a configuration: output below PATH_OUT unless --path_out is given
    input=("$target")
    if [[ " $* " != *" --path_out "* ]]; then
        input+=(--path_out "${PATH_OUT:-$SCRATCH/out_DESI_DR1}")
    fi
    echo "Configuration $target (${input[*]:1})"
fi

BACKEND=${BACKEND:-jax}
echo "Backend $BACKEND"
export PYTHONUNBUFFERED=1
if [ "$BACKEND" = numpy ]; then
    # --kill-on-bad-exit and "python -m mpi4py" make an uncaught exception on any
    # rank abort the whole job instead of hanging until the walltime.
    time OMP_NUM_THREADS=1 srun -n 128 --unbuffered --kill-on-bad-exit=1 python -m mpi4py \
        $cup1d_dir/scripts/data/data_sampler.py --stage sample "${input[@]}" \
        --numerical_backend numpy "$@"
else
    # one task, no MPI: JAX threads over the whole node
    export JAX_ENABLE_X64=1 JAX_PLATFORMS=cpu OMP_NUM_THREADS=128
    time srun -n 1 -c 256 --unbuffered \
        python $cup1d_dir/scripts/data/data_sampler.py --stage sample "${input[@]}" \
        --numerical_backend jax "$@"
fi

echo "Job finished at: $(date)"
