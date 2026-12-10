"""Resolution correction of the emulated P1D (MP-Gadget training boxes).

``accel2_r50_r25``: the P1D ratio of two ACCEL2 grid simulations with the same box and
phases (160 Mpc/h), cells 26 and 52 kpc/h (l160_r25 / l160_r50), at a common mean flux,
fitted on 0.1 < k < 6/Mpc at z = 2.0, 2.6, 3.0, 4.0, 5.0
(``scripts/validation/accel2_convergence/accel2_resolution.py``):

    P(26 kpc/h) / P(52 kpc/h) = exp[S(k, z)],
    S = L / (1 + exp(-B (ln k - ln k_t))) + C k^2,

with ln L, ln k_t, ln B, ln C quadratic in ln((1 + z) / 4); k in 1/Mpc. The fit residuals are
< 0.3% rms above k = 0.3/Mpc. The training boxes (67.5 Mpc, 768^3 particles: 59 kpc/h by
box / particles per side) are taken to be at the coarser resolution, so the correction brings
the emulator to the resolution of the finer run. Outside z = 2-5 the redshift is clipped.

Two cases for the large scales. ``accel2_r50_r25`` assumes each run kept its own mean flux: a
per-z mean-flux shift was fitted jointly (through the mpg_central P1D response) and is not part
of the correction. ``accel2_r50_r25_samemf`` assumes both runs were rescaled to the same mean
flux (ACCEL2 paper, Eq. 5): the large-scale offset is then a resolution effect, kept as an
amplitude D(z) (quadratic in y) added to S: +4.5% at z = 2, -5.6% at z = 3, -12.6% at z = 4.
"""
import numpy as np

# [ln L, ln k_t, ln B, ln C], each (c0, c1, c2) in y = ln((1 + z) / 4)
_THETA = {
    "accel2_r50_r25": np.array([-1.032578, 5.24767, 7.959593, 1.21111, 6.907964, 14.91288,
                                -0.018269, -1.948679, 2.300006, -5.781695, 2.441677, -1.782521]),
    "accel2_r50_r25_samemf": np.array([-1.112354, 4.898842, 8.008561, 0.952602, 6.114834, 16.000655,
                                       0.044887, -1.626054, 1.46768, -5.87478, 1.782831, -0.145089]),
}
# amplitude D(z) = d0 + d1 y + d2 y^2 (only for the forms that keep the large-scale offset)
_AMPLITUDE = {"accel2_r50_r25_samemf": np.array([-0.057482, -0.347714, 0.018388])}
Z_RANGE = (2.0, 5.0)
FORMS = tuple(_THETA)


def log_correction(k_iMpc, z, form="accel2_r50_r25"):
    """S(k, z) = ln[P1D(fine) / P1D(coarse)]; zero where k <= 0 (padding)."""
    if form not in _THETA:
        raise ValueError(f"unknown resolution correction {form!r}; available: {FORMS}")
    p = _THETA[form]
    k = np.asarray(k_iMpc, dtype=float)
    z = np.clip(np.asarray(z, dtype=float), *Z_RANGE)
    y = np.log((1 + z) / 4)
    lnL, lnkt, lnB, lnC = (p[3 * j] + p[3 * j + 1] * y + p[3 * j + 2] * y ** 2 for j in range(4))
    with np.errstate(divide="ignore", invalid="ignore"):
        lk = np.log(np.where(k > 0, k, 1.0))
        s = np.exp(lnL) / (1 + np.exp(-np.exp(lnB) * (lk - lnkt))) + np.exp(lnC) * k ** 2
    if form in _AMPLITUDE:
        d = _AMPLITUDE[form]
        s = s + d[0] + d[1] * y + d[2] * y ** 2
    return np.where(k > 0, s, 0.0)


def resolution_factor(k_iMpc, zs, form="accel2_r50_r25"):
    """Multiplicative factor exp[S] for k of shape (..., n_z, n_k) and redshifts zs (n_z)."""
    zs = np.asarray(zs, dtype=float)
    return np.exp(log_correction(k_iMpc, zs[:, None], form))
