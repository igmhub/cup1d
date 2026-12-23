# PRIYA high-resolution P1D

Flux power spectra of the three high-resolution PRIYA simulations (2 x 3072^3
particles, 120 Mpc/h; Bird et al. 2023, arXiv:2306.05471; Fernandez et al. 2024,
arXiv:2309.03943). Used for simulation mocks only (`priya_0`, `priya_1`, `priya_2`),
read by `cup1d/p1ds/synthetic/data_priya.py`.

Unmodified copies of files in `dtau-48-48/hires/` of
https://github.com/sbird/lya_emulator, commit 27dac4f6c89b9126e141ed58316aff613d311c4f
(the repository states no license):

- `mf_emulator_flux_vectors_tau1000000.hdf5`: P1D [km/s] of 3 simulations x 10 mean
  fluxes, 13 redshifts (4.6 to 2.2), 102 k. `params` columns: tau0, then those of
  `emulator_params.json`. Mean flux: exp(-tau0 x 0.0023 (1+z)^3.65). Sightlines with
  tau > 1e6 (strong absorbers) are masked.
- `emulator_meanT.hdf5`: temperature at mean density [K], 17 redshifts (5.4 to 2.2).
- `emulator_params.json`: simulation parameters, names and ranges.

`gamma` and the pressure smoothing scale are not published.
