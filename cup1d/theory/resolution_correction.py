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

``sherwood_sph`` (SPH, the code family of MP-Gadget): from the Sherwood mass-resolution test
(Bolton et al. 2017, Fig. A4: 40 Mpc/h, common mean flux, 2048^3 = 20 kpc/h as reference). The MPG
resolution (59 kpc/h, M_gas ~2.7e6 Msun/h) lies between 1024^3 (39 kpc/h) and 512^3 (78 kpc/h):
ln P is interpolated between the two curves (weight 0.59 toward 512^3, in log M_gas). Fitted on
the analysis range only (log10 k = -2.75 to -1.15 s/km), per snapshot z = 2, 3, 4, 5 as
S_i = D_i + L_i / (1 + exp(-B_i (ln k - ln k_t,i))), and interpolated linearly in z
(``scripts/validation/sph_resolution/``). exp(S) at k = 2 and 3.5/Mpc: 1.00, 1.06 (z = 2);
1.04, 1.10 (z = 3); 1.08, 1.19 (z = 4); 1.11, 1.29 (z = 5).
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
# per-snapshot fits [D, ln L, ln k_t, ln B], S interpolated linearly in z between them
_TABLE = {"sherwood_sph": {2.0: [0.000148, -2.416407, 1.178479, 2.020729],
                           3.0: [-0.031572, 0.085280, 3.042458, 0.122263],
                           4.0: [-0.072869, 22.808258, 27.057627, -0.063768],
                           5.0: [-0.110707, 1.545189, 3.641441, 0.030977]}}
Z_RANGE = (2.0, 5.0)
FORMS = tuple(_THETA) + tuple(_TABLE)


def _log_correction_table(k, z, form):
    nodes = sorted(_TABLE[form])
    lk = np.log(np.where(k > 0, k, 1.0))
    s = np.zeros(np.broadcast(k, z).shape)
    for i, zi in enumerate(nodes):
        D, lnL, lnkt, lnB = _TABLE[form][zi]
        lo = nodes[i - 1] if i > 0 else zi
        hi = nodes[i + 1] if i + 1 < len(nodes) else zi
        w = np.where(z <= zi, (z - lo) / (zi - lo) if zi > lo else 1.0, (hi - z) / (hi - zi) if hi > zi else 1.0)
        w = np.clip(w, 0.0, 1.0)
        with np.errstate(over="ignore"):
            s_i = D + np.exp(lnL) / (1 + np.exp(-np.exp(lnB) * (lk - lnkt)))
        s = s + w * s_i
    return s


def log_correction(k_iMpc, z, form="accel2_r50_r25"):
    """S(k, z) = ln[P1D(fine) / P1D(coarse)]; zero where k <= 0 (padding)."""
    if form not in FORMS:
        raise ValueError(f"unknown resolution correction {form!r}; available: {FORMS}")
    k = np.asarray(k_iMpc, dtype=float)
    z = np.clip(np.asarray(z, dtype=float), *Z_RANGE)
    if form in _TABLE:
        return np.where(k > 0, _log_correction_table(k, z, form), 0.0)
    p = _THETA[form]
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
