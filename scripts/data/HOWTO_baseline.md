# DR1 baseline with the current code: what to run

Comparisons:

* **cup1d vs Cobaya (lya_interface)**, same configuration, with either emulator:
  LaCE GP (`configs/cm2026/cm2026_base.yaml`, the CM2026 baseline; `None` below) or
  ForestFlow GP (`configs/cm2026/cm2026_base_forestmpggp.yaml`). Minimizations:
  `lya_interface/notebooks/07_dr1_p1d_lace_cobaya_vs_cup1d` (laptop).
* **LaCE baseline vs DR1 paper**, cup1d.

Paper run: `$OUT/DESIY1_QMLE3/global_opt/CH24_mpgcen_gpr/chain_7`. Use the `lace` environment.
New runs go to `<data>/<variation or global_opt>/<emulator>/chain_N`, with emulator
`lace_mpg` or `forest_mpg_gp`.

## 1. Minimize (laptop, from the cup1d folder)

```bash
OUT=~/Proyectos/projects/lya/data/out_DESI_DR1
FF=configs/cm2026/cm2026_base_forestmpggp.yaml
python scripts/data/data_sampler.py $FF        --stage minimize --path_out $OUT   # ForestFlow GP
python scripts/data/data_sampler.py None       --stage minimize --path_out $OUT   # LaCE baseline (HCD in log)
python scripts/data/data_sampler.py HCD_linear --stage minimize --path_out $OUT   # LaCE, HCD linear
```

The last lines printed give the chi2, the folder, the parameters near a prior
bound, and whether the best fit is inside the emulator training hull. The
minimizer also saves the Gauss-Newton errors (the walkers of step 3 start from
them) and the frozen configuration: `--stage sample` uses that (except the
`mcmc` settings), not the YAML.

Then save the best fits as the package initial conditions (`data/ics/`, the
files these configurations read), commit and push them: the minimizations on
NERSC (step 3, when there is no minimizer result there) then start at the
minimum instead of far from it.

```bash
python scripts/data/save_ic.py $OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N   # DESIY1_QMLE3_forest_mpg_gp_ic_global.npy
python scripts/data/save_ic.py $OUT/DESIY1_QMLE3/global_opt/lace_mpg/chain_N        # DESIY1_QMLE3_lace_mpg_ic_global.npy
git add data/ics && git commit -m "ICs from the DR1 QMLE3 baseline best fits"
```

## 2. Look at the best fits

```bash
FFMIN=$OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N     # set N
BASE=$OUT/DESIY1_QMLE3/global_opt/lace_mpg/chain_N
LIN=$OUT/DESIY1_QMLE3/HCD_linear/lace_mpg/chain_N
PAPER=$OUT/DESIY1_QMLE3/global_opt/CH24_mpgcen_gpr/chain_7

# Delta2_star-n_star vs simulations with Gauss-Newton errors, best-fit P1D, summary (written in the first folder)
python scripts/data/minimizer_plots.py $BASE $LIN $FFMIN --paper $PAPER --unblind
# numbers: chi2 and star parameters vs the paper (--all: every parameter)
python scripts/data/compare_minimizers.py $PAPER $BASE $LIN $FFMIN --unblind
```

## 3. emcee with cup1d (NERSC)

Give the launcher the configuration (on Perlmutter, from the cup1d checkout, after `git pull`):

```bash
FF=configs/cm2026/cm2026_base_forestmpggp.yaml
# 1. test on the debug queue (10 burn-in + 20 steps, ~30 min limit)
sbatch -q debug -t 00:30:00 scripts/data/launch_sampler_gpu.sh $FF --test
# 2. once the test is fine: the production run on one A100 (shared queue, 2 h)
sbatch scripts/data/launch_sampler_gpu.sh $FF
#    or on a CPU node (preempt queue, 4 h, requeued; ~6x slower per step)
sbatch scripts/data/launch_sampler.sh $FF
# plots again from a chain (login node or laptop, no MPI); also works for a chain
# stopped before the end (no sampler_results.npy: extracted from emcee_chain.h5)
python scripts/data/data_sampler.py --stage plot --results $SCRATCH/out_DESI_DR1/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N
```

Baseline since 2026-12-11: `numerical_backend: auto` (JAX for the DR1+hires
forest_mpg_gp baseline and its mocks and forecasts, NumPy otherwise), emcee
with differential-evolution moves (`mcmc.moves: de`, autocorrelation time
~1.7x shorter than the stretch move on mpg_central), 512 walkers
(`mcmc.n_walkers_total`, since 2026-12-15) on CPU and GPU. emcee samples the
log posterior only; the derived quantities (`derived.npz`) are computed for the
stored chain at the end. Per emcee step: ~15-30 ms on one A100,
182 ms with JAX on one CPU node, 217 ms with NumPy on 128 MPI ranks. Both
launchers run JAX in a single task (no MPI). Configurations JAX does not
support stop with the reason; run them with NumPy on 128 ranks:
`sbatch --export=ALL,BACKEND=numpy scripts/data/launch_sampler.sh <configuration>`.

The chain starts from the newest `chain_N` of the configuration with a
`minimizer_results.npy`, below `$SCRATCH/out_DESI_DR1` (`PATH_OUT=... sbatch ...`
or `--path_out` to change it), and is written there. If there is none, the
minimizer runs first in the same job (new `chain_N`, rank 0 only): it may not
fit in the 30 min debug test, so then either submit the production run directly
or copy a laptop minimizer folder first
(`rsync -av $FFMIN perlmutter:'$SCRATCH'/out_DESI_DR1/DESIY1_QMLE3/global_opt/forest_mpg_gp/`).
The production run uses the `preempt` queue: it usually starts sooner than
`regular`, runs at least 2 h, and can then be stopped; it is put back in the
queue and continues `emcee_chain.h5` (same log file). Use `-q regular` for the
regular queue.
A given `chain_N` folder instead of the configuration samples exactly that one
(`launch_sampler.sh $SCRATCH/.../forest_mpg_gp/chain_N`).

The sampler settings (`mcmc` section) are the current CM2026 defaults with the
`mcmc` entries of the run's YAML on top, not those frozen in
`minimizer_results.npy` (they do not change the best fit); `--n_steps`,
`--n_burn_in`, `--n_walkers` and `--init_scale` override them. Defaults:
- Walkers: `n_walkers_total` (512; 0 means `n_walkers` x ndim); with NumPy on
  MPI ranks, rounded to the closest multiple of 2 x the ranks (emcee evaluates
  half of the walkers at a time, so every rank evaluates the same number).
- `init_scale: 1`: walkers start from the full Gauss-Newton spread of the best
  fit, already in the typical set (ln P about ndim/2 below the maximum); with
  0.1 they start at the maximum and take thousands of steps to spread out.
  Walkers outside the training hull are drawn again.
- Early stop: from step 10000 (`convergence_first_check`), every 10000 steps
  (`convergence_check_every`), tau is estimated on the second half of the chain,
  and the chain stops once that half exceeds 50 tau with tau stable to 5%
  (`converged_steps_over_tau`, `convergence_tau_rtol`). The chain runs at most
  `n_burn_in + n_steps` steps.
- Burn-in, decided once at the end (`adaptive_burn_in`): the larger of the
  log-posterior rule (chunks of 250 steps, `burn_in_chunk`, each summarized by
  the median ln P over its steps and all walkers; the burn-in ends at the first
  chunk within 3 sigma, `burn_in_nsigma`, of the median of the chunks), 1.5 tau
  of the second half (`burn_in_min_tau`) and `n_burn_in` (500).
- Thinning (`adaptive_thin`): the stored chain (`chain.npy`, `derived.npz`)
  keeps ~1500 steps per walker (`stored_steps_per_walker`): ~0.8 GB with 512
  walkers.
- `derived.npz`: Delta2_star, n_star and, at each emulator redshift, Delta2_p,
  n_p (blinded with the offsets of Delta2_star, n_star), mF, sigT_Mpc, gamma, kF_Mpc (comoving) and the
  ForestFlow Arinyo coefficients (bias, bias_eta, q1, q2, kvav, av, bv, kp).
  Chains written before 2026-12-15 have `blobs.npy` instead (star parameters
  only); every reader accepts both.
- Writing: the whole chain is kept in memory (70k steps x 512 walkers x 53
  parameters is ~15 GB; tau, burn-in and thinning at the end read it there) and written to `emcee_chain.h5` every
  `h5_flush_every` (5000) steps, at the end, and when the job is stopped
  (SIGTERM at the time limit or preemption). Writing every step cost 30-55 ms
  per step, more than the GPU likelihood.
- Progress: one line every `progress_every` (5000) steps with ms per step.
- An existing `chain_N/emcee_chain.h5` always continues (with its own walkers):
  move it aside to start again.

`star_posterior` overlays the DESI DR1 baseline chain
(`.../global_opt/CH24_mpgcen_gpr/chain_7`, next to the output folders), blinded
with the offsets of the run, so blinded and unblinded runs compare correctly.

The test writes everything (chain, `sampler_results.npy`, contours, traces,
posterior figures) to `chain_N/sampler_test/` and starts from scratch each
time, so the production `chain_N/emcee_chain.h5` is not touched. Check in
`logs/p1d_gpu.<jobid>.out` (GPU) or `logs/p1d_sam.<jobid>.out` (CPU) that:
- it finishes and writes the products (contours, traces, posterior figures);
- "Sampler run in ... s" divided by 30 is the time per step, to size the
  walltime of the production run;
- with NumPy (`BACKEND=numpy`): the line `MPI check: 128 ranks on 1 node(s) ...;
  every rank worked` appears (`IDLE ranks: [...]` lists ranks that never
  evaluated a walker).

Same for the LaCE baseline (`configs/cm2026/cm2026_base.yaml`, output in `.../global_opt/lace_mpg/chain_N`).

emcee runs one ensemble of `n_walkers` x ndim walkers whose evaluations are
shared by all MPI ranks (`mcmc.mpi_ensemble: independent` for the former one
ensemble per rank). The chain is written to `chain_N/emcee_chain.h5` every
5000 steps and when the job stops: submit it again and it continues (a job
killed without SIGTERM loses at most the last 5000 steps). At the end the log
prints the autocorrelation time (steps/tau should be > 50), the acceptance and
the fraction of points outside the training hull.

## 3b. Compare the chains

Delta2_star--n_star of the DR1 paper chain (LaCE), DR1 ForestFlow and
DR1+hires ForestFlow (copy the finished chain folders to the laptop first):

```bash
python scripts/data/compare_star.py \
    $OUT/DESIY1_QMLE3/global_opt/CH24_mpgcen_gpr/chain_7 \
    $OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N \
    $OUT/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_N \
    --labels "DR1 LaCE (paper)" "DR1 ForestFlow" "DR1+hires ForestFlow" \
    --out $OUT/star_comparison            # add --unblind for unblinded values
```

It writes `star_comparison_blinded.{pdf,png,txt}` (or `_unblinded`): the
posteriors together, and per run the median and 68% half-width, the shift from
the first run in units of its half-width, the correlation, the best-fit chi2
and the number of samples. Each chain is unblinded with its own offsets
(recorded in `sampler_results.npy`; DR1 offsets for older chains) and, without
`--unblind`, blinded again with those of the first chain folder, so all are on
the same footing.

With `--unblind` the plot also shows, dotted, the flat As--ns prior of each
chain mapped to Delta2_star--n_star (and `use_star_priors` if set), and the
table lists its extent; `--no_priors` turns it off.

Instead of the DR1 paper chain you can give its published Gaussian
approximation, `gaussian:DESI_DR1` (no chain to copy; no chi2 in the table).
Copy only the small files of the NERSC chains: `compare_star.py` reads
`derived.npz` (or `blobs.npy`), `lnprob.npy` and `sampler_results.npy`, not
`emcee_chain.h5` or `chain.npy`:

```bash
rsync -avP --exclude='emcee_chain.h5' --exclude='chain.npy' \
    perlmutter:'$SCRATCH/out_DESI_DR1/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N' \
    $OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/
python scripts/data/compare_star.py gaussian:DESI_DR1 \
    $OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N \
    --labels "DR1 LaCE (paper)" "DR1 ForestFlow" --out $OUT/star_comparison
```

## 4. Same configuration with Cobaya through lya_interface (NERSC)

The interface YAMLs are generated from the cup1d YAMLs (regenerate after changing them):

```bash
python scripts/config_from_cup1d.py ../cup1d/configs/cm2026/cm2026_base.yaml examples/dr1_cm2026_base_evaluate.yaml
python scripts/config_from_cup1d.py ../cup1d/configs/cm2026/cm2026_base_forestmpggp.yaml examples/dr1_cm2026_forestmpggp_evaluate.yaml
```

At the same point they give the native cup1d chi2 within 1e-4 (LaCE) and 1e-3 (ForestFlow).
Each chain folder freezes its interface and native configurations, so regenerating
the YAMLs does not change a running chain. On Perlmutter, from the lya_interface checkout (LaCE shown; for
ForestFlow use `dr1_cm2026_forestmpggp_evaluate.yaml` and `.../forest_mpg_gp/cobaya_mcmc`):

```bash
CONFIG=$PWD/examples/dr1_cm2026_base_evaluate.yaml
RUN_DIR=$CFS/data/DESIY1_QMLE3/global_opt/lace_mpg/cobaya_mcmc
sbatch --export=ALL,CONFIG=$CONFIG,RUN_DIR=$RUN_DIR scripts/nersc/prepare_job.sh   # best fit, covmat, YAML (CONFIG required)
sbatch --export=ALL,RUN_DIR=$RUN_DIR,NEW_CHAIN=1 scripts/nersc/mcmc_job_test.sh    # 30 min check
sbatch --export=ALL,RUN_DIR=$RUN_DIR scripts/nersc/mcmc_job.sh                     # production
```

Follow and plot it as in `lya_interface/scripts/nersc/HOWTO.md` (`chain_diagnostics.py $RUN_DIR`,
`chain_plots.py $RUN_DIR --unblind`). The job resources were tuned for the hires ForestFlow
run: check the time per step in the 30 min test.

## Before running on NERSC

`git pull` cup1d, lya_interface, LaCE and ForestFlow on Perlmutter.
