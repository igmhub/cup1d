# Recovery test of the pressure emulators

Which second pressure input should the ForestFlow emulator use? No emulator is selected before this test (user, 2026-12-23).
Three emulators of the pressure campaign (ForestFlow `scripts/training_emulators/pressure_v2/README.md`), trained on the 30 boxes only:

| Name | cup1d label | Inputs besides Delta2_p, n_p, mF, sigT, gamma | Kernel | Arinyo targets |
|---|---|---|---|---|
| A_ratio | `forest_mpg7p_ratio` | kF, ln(kF_filt / kF) | Matern-5/2 | fitted snapshot by snapshot |
| B_u0 | `forest_mpg7p_u0` | kF, u0 | RBF | fitted snapshot by snapshot |
| D_kfilt | `forest_mpg7p_kfilt` | kF, ln kF_filt | Matern-5/2 | fitted jointly in redshift (the forest_mpg7a recipe) |

kF: pressure-smoothing wavenumber measured in the simulation. kF_filt: wavenumber of the linear filtering scale, from the thermal
history. u0: energy injected by photoheating per unit gas mass up to that redshift, in eV per proton mass.

**Data** (6 per emulator, 18 chains): noiseless mocks from mpg_central, mpg_seed (other random phases), mpg_reio (other reionization
history), the average of nyx_central and nyx_seed (without nyx_seed at z = 3.8), the average of nyx_cgan_base and nyx_cgan_val; and
DR1+hires. Covariance: DESI DR1 + Karacayli 2022. Contaminants and resolution of the mocks: best fit of the base3 DR1+hires chain.

**Model:** `configs/hires/DR1hires_A_mpg7a.yaml` (4 redshift nodes per IGM history, 1 node per contaminant, resolution marginalized
analytically, covariance = data + emulator + arinyo_scatter + arinyo_bias, the last three measured for each emulator) with:

- hull: 2D projections of all the emulator inputs, cosmology included, the same at every redshift, 5% margin, no extension;
- IGM priors: the whole training range of each input at every redshift (`prior_range: training`);
- no extra error for mpg_reio-like histories yet (to be shown to the user before it is used).

DR1+hires is expected to press on the hull (its n_p is below the training range): it is run to see how much, not as a measurement.

## Steps

1. `export_bundles.py` (ForestFlow, `pressure_v2/`): bundles, leave-one-out covariances and error terms.
2. `make_configs.py`: `configs/model_<emulator>.yaml` (DR1+hires) and `configs/<emulator>_<mock>.yaml`.
3. `check_backends.py CONFIG`: native, prepared NumPy and JAX likelihoods agree (chi2 to 1e-8).
4. `run_minimizers.sh`: best fits with `interior_minimum.py` (interior-point Newton: the usual minimizers stop at the hull).
5. `launch_chains.sh`: one emcee chain per best fit, shared GPU queue.

Outputs: `$SCRATCH/out_DESI_DR1/pressure_recovery/<emulator>/<data>/chain_N`; logs and `jobs.txt` in `$SCRATCH/pressure_recovery`.
6. `analyze.py EMULATOR/DATA`, `prior_only.py <emulator>_mpg_central` (priors + hull, no data), `plot.py`: numbers and figures in
   `$SCRATCH/pressure_recovery/analysis`. Page: `docs/reports/2026-12-23_pressure_recovery.html` (builder `page_pressure_recovery.py`).

## Results (2026-12-23, 18 chains, all with about 50 autocorrelation times or more)

RMS over the five mocks of value minus truth, in units of the base3 forecast errors (0.0395 in Delta2_star, 0.0314 in n_star). The Nyx
average uses the corrected truth (n_s applied twice in its ICs, `../nyx_tilt`): Delta2_star 0.3379, n_star -2.3325.

| Emulator | Delta2_star, mean | n_star, mean | Delta2_star, best fit | n_star, best fit | DR1+hires chi2 (757 dof) | probability | gain with a 50% hull |
|---|---|---|---|---|---|---|---|
| A | 0.78 | 0.54 | 0.98 | 0.68 | 833.4 | 2.8% | 14.4 |
| B | 0.51 | 0.62 | 1.17 | 0.81 | 832.0 | 3.0% | 7.1 |
| D | 0.66 | 0.50 | 1.21 | 0.61 | 833.9 | 2.7% | 6.1 |

- Selection rule (user): no other mocks; take the emulator that does best here and whose DR1+hires fit stays inside the priors. B leads, by little.
- Priors and hull without data: n_star -2.298 +- 0.023, Delta2_star 0.314 +- 0.052 (A, D) and 0.350 +- 0.057 (B). n_star is set largely by the hull.
- DR1+hires: best fits on the hull; 66-78% of the samples use the 5% margin (67% with no data, mocks 37-54%); gamma presses on its limits.
- T0 near z = 3 is 1500-2400 K low for mpg_reio and the Nyx averages, the same with the three emulators.

Extra scripts: `refine_best_fit.py CONFIG` (best fits restarted from the chain, 5% and 50% hull), `corners.py stars|strip|DATA` (posteriors with the
priors drawn). `prior_only.py` and `analyze.py` need the 7-input hull (`theory.hull_suite`), and CPU JAX (set inside the scripts).
