# Was n_s applied twice in the Nyx initial conditions? (2026-12-23)

Claim of the Nyx collaborators: the IC code multiplies the tabulated CLASS power, already tilted, by k^(n_s - 1), so the ICs
hold k^(2 n_s - 1) at the nominal sigma8. The archive star parameters use n_s once.

- `matter_power_tilt.py [--z 4.6]`: stored matter power / CAMB (HMcode). Slope of the extra tilt against n_s - 1 over
  nyx_0-13 (0.1 < k < 2 / Mpc): 1.050 +- 0.015 at z = 4.6, 1.037 +- 0.017 at z = 5.4 (once: 0, twice: 1). nyx_central:
  -0.033 (twice: -0.034). **Confirmed for the hypercube and nyx_central.**
- `corrected_truth.py`: Delta2_star, n_star with the extra tilt; reproduces the shifts of the collaborator's table.
  nyx_central and nyx_seed 0.3602, -2.2987 -> 0.3379, -2.3327; with n_s = 0.96 (cgan, ACCEL2), if affected, 0.3573 -> 0.3314 and
  -2.3062 -> -2.3462.
- `flux_tilt.py`: the same tilt from the 3D flux power, for boxes without matter power. **Not conclusive:** the random phases of
  one box move the fitted tilt by ~0.1, the signal is 0.04. nyx_seed has the same configuration as nyx_central (user), so it is affected; cgan (base, val) and ACCEL2 are not verified: they
  need their IC configuration (PrimordialIndex) or matter power. The ACCEL2 paper (arXiv:2407.04473) describes Zel'dovich ICs at
  z = 200 from transfer functions, without naming the code.
- `accel2_tilt.py`, `accel2_large_scales.py`: ACCEL2 P3D (`p1d/accel2/frontier_grid/p3d_from_sim`, uploaded 2026-12-23), 640 Mpc/h
  box. **Not conclusive:** the Arinyo fit to k < 1 / Mpc gives d = -0.044 +- 0.012 (z = 2.6), -0.046 +- 0.012 (z = 3.0), -0.023 +- 0.012
  (z = 3.6), i.e. twice, but it moves to +0.06 for k < 4 / Mpc. On the largest scales (k < 0.3 / Mpc, linear terms in k, corrected
  with a control of known tilt) d is about 0 +- 0.02, i.e. once. The nonlinear flux terms move d as much as the signal (0.04).
  Settling it needs the IC configuration or the matter power.
