#!/bin/bash
# emcee for one configuration on one A100 GPU with the JAX backend (2026-12-11
# baseline): same usage as launch_sampler.sh (see scripts/data/HOWTO_baseline.md),
#
#   sbatch scripts/data/launch_sampler_gpu.sh configs/cm2026/cm2026_base_forestmpggp.yaml
#   sbatch scripts/data/launch_sampler_gpu.sh $SCRATCH/out_DESI_DR1/.../forest_mpg_gp/chain_N
#   sbatch -q debug -t 00:30:00 scripts/data/launch_sampler_gpu.sh <configuration or chain_N> --test
#
# Only configurations that JAX supports (DR1+hires forest_mpg_gp baseline, its
# mocks and forecasts); others stop with the reason. ~15-30 ms per emcee step
# with 530 walkers (vs 217 ms with NumPy on a 128-rank CPU node). The chain is
# kept in memory and written every mcmc.h5_flush_every steps, at the end, and
# when Slurm stops the job (SIGTERM); resubmitting continues emcee_chain.h5.
#SBATCH -A desi_g
#SBATCH -C gpu
#SBATCH -q shared
#SBATCH -t 02:00:00
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 32
#SBATCH --gpus=1
#SBATCH -J p1d_gpu
#SBATCH -o logs/p1d_gpu.%j.out
#SBATCH -e logs/p1d_gpu.%j.err

echo "Job started at: $(date)"

mkdir -p logs

target=$1
shift  # remaining arguments (e.g. --test) go to data_sampler.py
if [ -z "$target" ]; then
    echo "usage: sbatch launch_sampler_gpu.sh <configuration, chain_N folder or minimizer_results.npy> [--test]"
    exit 1
fi

source $HOME/miniconda3/bin/activate lace

cup1d_dir=$(python -c "from cup1d.utils.utils import get_path_repo; print(get_path_repo('cup1d'))")
echo "cup1d $(git -C $cup1d_dir rev-parse --short HEAD) ($(git -C $cup1d_dir branch --show-current))"
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader

if [ -d "$target" ] || [[ "$target" == *.npy ]] || [[ "$(basename "$target")" == chain_* ]]; then
    echo "Sampling from $target"
    input=(--results "$target")
else
    input=("$target")
    if [[ " $* " != *" --path_out "* ]]; then
        input+=(--path_out "${PATH_OUT:-$SCRATCH/out_DESI_DR1}")
    fi
    echo "Configuration $target (${input[*]:1})"
fi

export JAX_ENABLE_X64=1 XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONUNBUFFERED=1
time srun -n 1 --unbuffered python $cup1d_dir/scripts/data/data_sampler.py --stage sample \
    "${input[@]}" --numerical_backend jax "$@"

echo "Job finished at: $(date)"
