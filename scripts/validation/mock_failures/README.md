# Why some MPG and Nyx mocks fail (2026-12-10)

- `emulator_small_scales.py` (`--stage fit|mocks|exact|all`): full and leave-one-out forest_mpg_gp P1D at
  each MPG simulation's own inputs, against its Arinyo fit and against the smoothed measured P1D used by
  the cup1d mocks; Arinyo-parameter pulls; training-set inputs; emulator-exact mock P1D files
  (`$SCRATCH/mock_failures/emu_exact/<box>_fullgp_p1d.npz`, for `mock_p1d_file`). Outputs in
  `$SCRATCH/mock_failures/emulator/`.
- `parameter_space.py`: distance of each hypercube box to the nearest other training simulation and its
  edge inputs, against the least-squares shifts (`$SCRATCH/minimizer_lsq/all/summary.json`).

## Results

In the fitted k range (up to 0.063 s/km) the L1O emulator matches the mocks to ~0.3-1%, with coherent
1-2% offsets for a few boxes (mpg_13, 18, 24, 14, 26) and -5% for mpg_28; this does not track the boxes with
large shifts (mpg_0 and mpg_7 are emulated to 0.5% and 0.3%). Position in the training set does not predict
the shift either, but edge boxes have more degenerate minima. Details in `docs/lessons_learned.md`.
