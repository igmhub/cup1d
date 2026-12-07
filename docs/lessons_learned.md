# Lessons learned

Short, dated notes on what was tried, what was measured and what was decided,
so that the same questions are not reopened. Newest first.

## 2026-12-07 — Cost of analytic marginalization of the HCD amplitudes

- First implementation (`Likelihood._marg_templates`): one observation-model
  call per template (a = 0 plus 8 unit vectors = 9 emulator calls) was about
  4x slower per likelihood evaluation than sampling the amplitudes
  (DR1 + Karacayli2022, `forest_mpg_gp`: 186 s vs 44 s per 1000 evaluations).
- Fix: stack the 9 variants along the batch axis and call the emulator once
  (`_tile_rows`). The emulator cost depends on the cosmology/IGM inputs,
  which are the same in the 9 variants, not on the contaminant amplitudes.
  After the fix: 0.247 s vs 0.230 s per evaluation (+7%), still exact
  (stage 0: |d chi2| < 1e-11).
- Rule: an "extra" evaluation of the observation model that only changes
  linear contaminants must reuse the emulator call; always time it against
  the sampled version before adopting it.
- Decision rule set by the user: if marginalization is really ~4x slower per
  evaluation, drop it and keep sampling and minimizing every parameter.
  At +7% it stays as an option; whether it is adopted depends on the
  validation in `scripts/validation/hcd_analytic_marg/` (posteriors of
  Delta2_star / n_star, chain convergence).
- Caveat: the Gaussian marginalization has no positivity bound. Most HCD
  amplitudes other than `HCD_damp1` have large P(a < 0) under it, so it is a
  different prior from the flat positive one of the sampled runs.

## 2026-12-07 — HCD amplitude parametrization

- Log amplitudes (`otype: exp`, `HCD_damp* = -10` as null) have a prior
  ~1/A, which is not integrable at A = 0: undetected amplitudes wander to
  very negative log values and slow chain convergence.
- Linear amplitudes (`otype: const`) with flat priors `[0, max]` behave
  well and reach chi2 792.46 (log baseline 792.48), but put a hard wall at 0.
- Candidate under discussion: A = s^2 with s >= 0 (flat in s, i.e. prior
  ~A^(-1/2) on A: integrable, positive, nearly linear away from 0).
