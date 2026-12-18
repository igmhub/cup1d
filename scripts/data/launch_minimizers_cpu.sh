#!/bin/bash
# Minimizers of several configurations in parallel on one CPU node (JAX on CPU), before
# GPU jobs that only sample (sbatch scripts/data/launch_sampler_gpu.sh <chain_N>):
#
#   sbatch scripts/data/launch_minimizers_cpu.sh config1.yaml config2.yaml ...
#
# Each configuration writes minimizer_results.npy to a new chain_N of its own out_folder
# (32 hardware threads = 16 physical cores each, up to 8 at once). Saves GPU time: the minimizer of the DR1+hires
# baseline from the model defaults takes ~4 min.
#SBATCH -A desi
#SBATCH -C cpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 1
#SBATCH -J p1d_min
#SBATCH -o logs/p1d_min.%j.out
#SBATCH -e logs/p1d_min.%j.err

echo "Job started at: $(date)"
mkdir -p logs
if [ $# -eq 0 ]; then
    echo "usage: sbatch launch_minimizers_cpu.sh <configuration> [...]"
    exit 1
fi
source $HOME/miniconda3/bin/activate lace
cup1d_dir=$(python -c "from cup1d.utils.utils import get_path_repo; print(get_path_repo('cup1d'))")
echo "cup1d $(git -C $cup1d_dir rev-parse --short HEAD) ($(git -C $cup1d_dir branch --show-current))"

export JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=16
mkdir -p logs/minimizers
for config in "$@"; do
    name=$(echo "$config" | sed 's#configs/##; s#/#_#g; s#.yaml##')
    srun -n 1 -c 32 --exact --unbuffered python $cup1d_dir/scripts/data/data_sampler.py "$config" \
        --stage minimize --path_out "${PATH_OUT:-$SCRATCH/out_DESI_DR1}" \
        > logs/minimizers/$name.$SLURM_JOB_ID.log 2>&1 &
done
wait
for config in "$@"; do
    name=$(echo "$config" | sed 's#configs/##; s#/#_#g; s#.yaml##')
    echo "$config: $(grep 'Minimizer done' logs/minimizers/$name.$SLURM_JOB_ID.log || echo FAILED)"
done
echo "Job finished at: $(date)"
