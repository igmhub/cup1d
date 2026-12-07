#!/bin/bash
# Stages 1-2: minimizer of the linear-HCD and of the analytically marginalized
# configuration, in parallel on one CPU node (they also run on a login node:
# python scripts/data/data_sampler.py <yaml> --stage minimize --path_out <root>/<name>).
# Submit from the cup1d repository:
#   sbatch scripts/validation/hcd_analytic_marg/run_minimizers.sh
#SBATCH -A desi
#SBATCH -q regular
#SBATCH -t 02:00:00
#SBATCH --constraint=cpu
#SBATCH --nodes=1
#SBATCH -J hcd_min
#SBATCH -o logs/hcd_min.%j.out

source $HOME/miniconda3/bin/activate lace
here=scripts/validation/hcd_analytic_marg
root=${ROOT:-$SCRATCH/hcd_marg_validation_ext}  # _ext: with hull_extend (the first runs, without it, are in hcd_marg_validation)
mkdir -p logs

for name in linear marg; do
    srun -n 1 -c 128 --exact --unbuffered python scripts/data/data_sampler.py \
        $here/hires_ff_hcd_$name.yaml --stage minimize --path_out $root/$name \
        > logs/hcd_min_$name.$SLURM_JOB_ID.out 2>&1 &
done
wait
echo "Job finished at: $(date)"
