# DR1hires_A_mpg7a validation configurations

The reference files are ../DR1hires_A_mpg7a.yaml and ../DR1_A_mpg7a.yaml.
The published settings are in ../../cm2026/DR1_CM26.yaml. The manifest
lists the variations relative to the cup1d root.

- hcd varies four amplitude priors and one or two nodes, with common upper
  physical amplitude limits. The published log prior starts at exp(-10);
  the other choices reach zero. With two nodes the interpolation is in the
  sampled amplitude coordinate, so the shape between nodes also changes.
- metals varies one or two Si II–Si II amplitude and damping nodes and
  supplies an independent multiplicative template. The amplitude of the
  multiplicative option is dimensionless and has its own bounds.
- direct_arinyo keeps the A contaminants and marginalized resolution.
  Simulation-prior configurations currently use the archived Arinyo training
  ranges. Run hull_arinyo_priors.py with the reference and selected direct
  YAML to generate bounds from the current mpg7a input hull. The generated
  bounds are marginal over accepted inputs and redshift nodes. The NPZ
  preserves the joint pushforward for future correlated priors.
- mocks/nyx_cgan_average.yaml uses the existing common-redshift and common-k
  average of nyx_cgan_base and nyx_cgan_val, with geometric P1D and mean flux
  averaging as for nyx_avg. The matching Nyx archive is required.
- data_validation contains data splits, leave-one-redshift-out analyses and
  HIRES k cuts. Full observational covariance submatrices follow the cuts.
- model_validation varies the Arinyo discrepancy covariance. Project the raw
  or seed-subtracted fractional covariance with project_arinyo_covariance.py
  and point the corresponding environment variable in the YAML at the
  generated file. Both DESI and HIRES share a correlated discrepancy.

Scripts under scripts/validation/a_mpg7a support configuration validation,
forward-only prior predictive checks, fixed-observational-covariance pressure
feature scores and comparison of archived chain shifts. The existing
scripts/data/data_sampler.py accepts each YAML for later inference on NERSC.

The Arinyo discrepancy was measured after the P1D projection and belongs at
that level. A covariance in the fitted coefficients would require a
calibrated coefficient residual distribution and would only span
coefficient-induced P1D shapes. No mean shift is applied.

Since 2026-12-22 the reference has no training hull (flat priors only) and its
emulator covariance is emulator + arinyo_scatter + arinyo_bias (emu_cov_terms). The arinyo_cov
files hold the same misfit, so those two configurations set
emu_cov_terms: [emulator].
