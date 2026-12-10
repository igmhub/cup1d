"""P1D effect of single-fluid initial conditions (Nyx and ACCEL2 simulations).

All Nyx simulations and ACCEL2 were started with single-fluid initial conditions
(baryons and dark matter with the same transfer function); MP-Gadget, the training
set of the emulators (and the right choice for observations), uses two-fluid initial
conditions. ``single_fluid_ic_ratio`` gives P1D(single-fluid) / P1D(two-fluid);
Nyx and ACCEL2 mocks are divided by it only if ``mock_ic_correction`` is set (off by
default since 2026-12-10: it biases Nyx mocks against the MPG emulators), so that they
correspond to two-fluid initial conditions, as the emulator. Measured on the pair
nyx_3 / nyx_3_ic (same phases; ``scripts/validation/nyx_ic_correction/nyx_ic_ratio.py``).
Forms (``FORMS``):

* ``"nyx_team"`` (default): at the **same IGM** (mean flux, T0, gamma), the ratio is
  1 / C, with C the Nyx team's ``ref_nyx_ic_correction`` (= two-fluid / single-fluid
  at fixed IGM; matches nyx_3 / nyx_3_ic at the same mean flux to < 0.3%, and barely
  depends on the IGM). The mock is multiplied by C (2-4.5% lower), consistent with an
  IGM truth that holds the recorded mean flux of the simulation.
* ``"native_plateau"``, ``"native_logistic"``: each run at its **own** mean flux (the
  single-fluid run has a higher mean flux, by 0.6% at z = 2.2 to 11% at z = 4.6), so
  the ratio is below 1 (0.976 at z = 2.2, 0.98 at 3.0, 0.93 at 4.6). Consistent only
  with a two-fluid mean flux in the truth (``single_fluid_mean_flux_ratio``).
  ``native_logistic`` is L(z) + (U(z) - L(z)) / (1 + exp(-B(z) (ln k - ln k_t(z))))
  with U, ln(U - L), ln k_t and ln B quadratic in z - 3 (k in s/km, z = 2.2-4.6);
  ``native_plateau`` is U(z), constant in k. The logistic's low-k step (2-3 lowest
  modes of the box) raised the nyx_central chi2 at its IGM truth from 42 to 300.
"""

import numpy as np

# U, ln(U - L), ln k_t, ln B: coefficients of 1, (z - 3), (z - 3)^2
_COEFFS = np.array([
    [0.98017, -0.00633803, -0.0148246],
    [-2.56373, -0.000275601, -0.126937],
    [-6.08644, -0.0872999, 0.0191893],
    [2.65439, 0.246292, -0.677782],
])
_Z_RANGE = (2.2, 4.6)


FORMS = ("nyx_team", "native_plateau", "native_logistic")


def single_fluid_ic_ratio(k_ikms, z, form="nyx_team"):
    """P1D(single-fluid IC) / P1D(two-fluid IC) at wavenumbers ``k_ikms`` (s/km), redshift ``z``.

    ``form``: one of ``FORMS``. Outside the fitted redshift range the coefficients
    are evaluated at its edge.
    """
    if form not in FORMS:
        raise ValueError(f"single-fluid IC form {form!r} not in {FORMS}")
    if form == "nyx_team":
        # C = two-fluid / single-fluid at fixed IGM
        from cup1d.models.contaminants.model_contaminants import ref_nyx_ic_correction
        return 1 / np.asarray(ref_nyx_ic_correction(np.asarray(k_ikms, dtype=float), [z])[0])
    y = float(np.clip(z, *_Z_RANGE)) - 3.0
    upper, log_d, log_kt, log_b = _COEFFS @ np.array([1.0, y, y * y])
    if form == "native_plateau":
        return np.full(np.shape(k_ikms), upper)
    lower = upper - np.exp(log_d)
    x = np.log(np.asarray(k_ikms, dtype=float))
    return lower + (upper - lower) / (1 + np.exp(-np.exp(log_b) * (x - log_kt)))


# mean flux of nyx_3 / nyx_3_ic at the same UV background (z = 3.6 broken in nyx_3)
_MF_Z = np.array([2.2, 2.4, 2.6, 2.8, 3.0, 3.2, 3.4, 3.8, 4.0, 4.2, 4.4, 4.6])
_MF_RATIO = 1 + 0.01 * np.array([0.61, 0.76, 0.97, 1.22, 1.57, 2.01, 2.60, 4.35, 5.53, 7.00, 8.86, 10.94])


def single_fluid_mean_flux_ratio(z):
    """Mean flux single-fluid / two-fluid IC at the same UV background (nyx_3 / nyx_3_ic),
    interpolated in log; constant beyond z = 2.2-4.6."""
    return np.exp(np.interp(z, _MF_Z, np.log(_MF_RATIO)))


def has_single_fluid_ic(sim_label):
    """Whether the simulation was run with single-fluid initial conditions (Nyx, ACCEL2)."""
    return sim_label.startswith("nyx") and sim_label != "nyx_3_ic" or sim_label == "accel2"
