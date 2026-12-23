"""Extra tilt of the linear power of the ACCEL2 boxes from their 3D flux power (same fit as flux_tilt.py).

    python scripts/validation/nyx_tilt/accel2_tilt.py

n_s = 0.96: d = 0 if n_s entered the ICs once, -0.04 if twice. The 640 Mpc/h box has 150 times the volume of the hypercube
boxes, so its random phases hardly matter; what remains is the freedom of the nonlinear terms, tested with kmax, the
redshift and the smallest k. The linear power is taken from CLASS-like CAMB and from Eisenstein-Hu without wiggles (the
paper quotes both for the transfer functions).
"""
import glob
import os

import camb
import numpy as np
from joblib import Parallel, delayed
from scipy.optimize import least_squares

FOLDER = "/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/p3d_from_sim"
H, OM, OB, NS = 0.675, 0.31, 0.0487, 0.96


def linear(z):
    p = camb.set_params(H0=100 * H, ombh2=OB * H**2, omch2=(OM - OB) * H**2, mnu=0, ns=NS, As=2.15865e-9, tau=0.06, lmax=100,
                        WantTransfer=True, kmax=20, redshifts=[z])
    k, _, p = camb.get_results(p).get_linear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    return k, p[0]


def eisenstein_hu(k):
    """P(k) shape without wiggles (Eisenstein and Hu 1998, eqs. 26-31), k in 1/Mpc."""
    om, ob, theta = OM * H**2, OB * H**2, 2.7255 / 2.7
    s = 44.5 * np.log(9.83 / om) / np.sqrt(1 + 10 * ob**0.75)
    a = 1 - 0.328 * np.log(431 * om) * OB / OM + 0.38 * np.log(22.3 * om) * (OB / OM) ** 2
    gamma = OM * H * (a + (1 - a) / (1 + (0.43 * k * s) ** 4))
    q = k / H * theta**2 / gamma
    l0 = np.log(2 * np.e + 1.8 * q)
    return k**NS * (l0 / (l0 + (14.2 + 731 / (1 + 62.5 * q)) * q**2)) ** 2


def fit(box, z, kmax, kmin=0.0, shape="camb", floor=0.01):
    d = np.loadtxt(glob.glob(f"{FOLDER}/{box}/plt*_{z}_*pkmu.txt")[0])
    k, mu, n, pf = d[:, 3] * H, d[:, 4], d[:, 2], d[:, 5] / H**3
    use = (n > 0) & (k < kmax) & (k > kmin) & (pf > 0)
    k, mu, n, pf = k[use], mu[use], n[use], pf[use]
    kl, pl = linear(float(z))
    plin = np.exp(np.interp(np.log(k), np.log(kl), np.log(pl)))
    if shape == "eh":
        plin = eisenstein_hu(k) * np.exp(np.interp(np.log(0.7), np.log(kl), np.log(pl))) / eisenstein_hu(np.array([0.7]))
    d2 = k**3 * plin / (2 * np.pi**2)
    error = np.sqrt(2 / n + floor**2)

    def residual(x, tilt=None):
        b, beta, q1, kv, av, bv, kp = x[:7]
        t = x[7] if tilt is None else tilt
        return (np.log(b**2 * (1 + beta * mu**2) ** 2 * plin) + q1 * d2 * (1 - (k / kv) ** av * mu**bv) - (k / kp) ** 2
                + t * np.log(k / 0.7) - np.log(pf)) / error

    low, high = [0.02, 0.3, -1, 0.2, 0.1, 0.5, 3, -0.6], [0.6, 4, 3, 30, 2, 3, 60, 0.6]
    start = [[0.12, 1.5, q, 1.0, 0.5, 1.6, kp, 0.0] for q in (0.3, 0.8) for kp in (10, 20)]
    scale = [0.1, 1, 0.5, 1, 0.5, 1, 10, 0.1]
    best = min((least_squares(residual, s, bounds=(low, high), x_scale=scale) for s in start), key=lambda r: r.cost)
    cov = np.linalg.pinv(best.jac.T @ best.jac)
    fixed = [2 * min(least_squares(residual, s[:7], bounds=(low[:7], high[:7]), x_scale=scale[:7], args=(t,)).cost for s in start)
             for t in (0.0, NS - 1)]
    return tuple(float(v) for v in (best.x[7], np.sqrt(cov[7, 7]), 2 * best.cost, len(k), fixed[0] - fixed[1]))


if __name__ == "__main__":
    cases = [(b, z, kmax, 0.0, s) for b in ("l640_r100", "l320_r50", "l320_r100", "l160_r25") for z in ("2.6", "3.0", "3.6")
             for kmax in (1.0, 2.0, 4.0) for s in (("camb", "eh") if b == "l640_r100" else ("camb",))]
    out = Parallel(12)(delayed(fit)(*c) for c in cases)
    print("d: extra tilt (once 0, twice -0.04); D: chi2(once) - chi2(twice), positive favours twice")
    for c, r in zip(cases, out):
        print(f"{c[0]:10s} z {c[1]} kmax {c[2]} {c[4]:4s}: d = {r[0]:+.4f} +- {r[1]:.4f}  chi2/n {r[2]:.0f}/{r[3]:.0f}  D = {r[4]:+.1f}")
