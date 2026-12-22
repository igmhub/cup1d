# DR1 and HIRES likelihood review tracker

The dated DR1 + HIRES likelihood review PDF remains the original review. This
file tracks implementation and validation alongside the analysis definitions.

| Analysis | Configuration | Data | Emulator |
|---|---|---|---|
| DR1hires_A_mpg7a | configs/hires/DR1hires_A_mpg7a.yaml | DESI DR1 QMLE3 and Karaçaylı 2022 | forest_mpg7a |
| DR1_A_mpg7a | configs/hires/DR1_A_mpg7a.yaml | DESI DR1 QMLE3 | forest_mpg7a |
| DR1_CM26 | configs/cm2026/DR1_CM26.yaml | DESI DR1 QMLE3 | lace_mpg |

The A configurations use four nodes per IGM history and one per active HCD
and metal history, including both Si II–Si II families. Eleven DESI resolution
coefficients are marginalized analytically with the linear response and
independent zero-centered Gaussian priors of width 0.1. DR1_CM26 wraps the
current implementation of the published configuration.

| Review section | Status |
|---|---|
| 2.1 HIRES bin edges | Corrected for measurement and synthetic layout. The 121 selected centers match the published binning. |
| 2.2 Forecast truth | mpg7a truth enables the simulation filtering history. LaCE packages the 30 hypercube runs and seven archive validation runs. The Puchwein-history run uses the archived LaCE_manager table and a one-zone early temperature history. The byte identity of that table with the original simulation input is unverified. A full mpg7a forecast requires the trained bundle. |
| 2.3 Result reconstruction | Preserve frozen nested settings and record physical best-fit coordinates and Gaussian priors. External assets still need archiving for exact future reconstruction. |
| 3 Arinyo discrepancy | Estimated raw residual covariance and a two-seed sensitivity diagnostic. The central/seed comparison supplies one noise direction. Calibrating the covariance on more realizations remains open. |
| 4.2 Covariance projection | A configurations interpolate relative residuals in k and z and use the forward-model bin weights. |
| 11.3 Covariance inflation | In the A configurations only DESI statistical errors are scaled by 1.05. Resolution is scoped through syst_data_labels. |

The historical CMA-ES study is documented in lessons_learned.md under December
20. Its script and saved results are referenced there under the NERSC scratch
tree. Keep any recovered result with the resolved configuration, emulator and
covariance assets, optimizer seed and objective, and parameter bounds.

## Validation configurations and December 22 CPU benchmark

- The configuration manifest is configs/hires/A_mpg7a/manifest.txt.
- Six CPU JAX candidates were trained on the same nominal-flux hypercube
  snapshots, using the locally available arinyo_fixp3d targets. The conditional
  grouped score favored kF. The two independent central-box realizations put
  kF plus kF_filt first when weighted by the DR1+HIRES measurement covariance.
  Refit hyperparameters within each fold before selecting a production model.
- The raw and seed-subtracted Arinyo P1D covariance terms have been projected
  onto the observed data vector. The covariance variation YAMLs leave the
  prediction mean intact and include shared DESI–HIRES errors.
- Remaining tests, including archiving the production mpg7a and CMA-ES
  products, are listed in remaining_tests.md.
