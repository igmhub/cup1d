"""ACCEL2 640 Mpc/h box, largest scales only: extra tilt with simple nonlinear terms, and a control with fake spectra.

    python scripts/validation/nyx_tilt/accel2_large_scales.py

Nonlinear terms: 'k2' = -(c0 + c1 mu^2) k^2; 'k1' = (c0 + c1 mu^2) k; 'both' = the two. Bins of the three fits are the same, so the
spread of d says how much the assumption matters. Control: Arinyo spectra with the best-fit parameters of the box at kmax = 1
and a known tilt (0 or -0.04), 100 noise realizations, same fits: is d recovered?
"""
import glob

import numpy as np
from accel2_tilt import FOLDER, H, NS, linear


def load(z, box="l640_r100"):
    d = np.loadtxt(glob.glob(f"{FOLDER}/{box}/plt*_{z}_*pkmu.txt")[0])
    k, mu, n, pf = d[:, 3] * H, d[:, 4], d[:, 2], d[:, 5] / H**3
    use = (n > 0) & (pf > 0) & (k < 1.0)
    kl, pl = linear(float(z))
    return k[use], mu[use], n[use], pf[use], np.exp(np.interp(np.log(k[use]), np.log(kl), np.log(pl)))


def fit(k, mu, n, pf, plin, kmax, terms):
    """Linear fit in ln P after one iteration on beta (Gauss-Newton): returns d, error, chi2, chi2(once) - chi2(twice)."""
    use = k < kmax
    k, mu, w, y = k[use], mu[use], np.sqrt(n[use] / 2), np.log(pf[use] / plin[use])
    y = y + 1 / n[use]  # mean of ln of a noisy power: -1/n for relative variance 2/n
    base = {"k2": [k**2, mu**2 * k**2], "k1": [k, mu**2 * k], "both": [k**2, mu**2 * k**2, k, mu**2 * k]}[terms]
    beta, out = 1.5, None
    for _ in range(15):
        kaiser = 2 * np.log(1 + beta * mu**2)
        slope = 2 * mu**2 / (1 + beta * mu**2)
        a = np.column_stack([np.ones_like(k), slope, *base, np.log(k / 0.1)])
        x, *_ = np.linalg.lstsq(a * w[:, None], (y - kaiser) * w, rcond=None)
        beta += x[1]
    a_w, r = a * w[:, None], (y - 2 * np.log(1 + beta * mu**2)) * w
    cov = np.linalg.inv(a_w.T @ a_w)
    chi2 = lambda t: np.sum((r - t * a_w[:, -1] - a_w[:, :-1] @ np.linalg.lstsq(a_w[:, :-1], r - t * a_w[:, -1], rcond=None)[0]) ** 2)
    return x[-1], np.sqrt(cov[-1, -1]), np.sum((r - a_w @ np.linalg.lstsq(a_w, r, rcond=None)[0]) ** 2), use.sum(), chi2(0) - chi2(NS - 1)


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    for z in ("2.0", "2.6", "3.0", "3.6"):
        k, mu, n, pf, plin = load(z)
        d2 = k**3 * plin / (2 * np.pi**2)
        for kmax in (0.2, 0.3, 0.5, 0.7):
            text = f"z {z} kmax {kmax}:"
            for terms in ("k2", "k1", "both"):
                r = fit(k, mu, n, pf, plin, kmax, terms)
                text += f"  {terms}: {r[0]:+.4f} +- {r[1]:.4f} (chi2 {r[2]:.0f}/{r[3]}, D {r[4]:+.1f})"
                bias = []
                for tilt in (0.0, NS - 1):
                    model = 0.012 * (1 + 1.5 * mu**2) ** 2 * plin * (k / 0.7) ** tilt * np.exp(
                        0.6 * d2 * (1 - (k / 0.6) ** 0.45 * mu**1.6) - (k / 12) ** 2)
                    fake = [fit(k, mu, n, model * rng.gamma(n / 2, 2 / n), plin, kmax, terms)[0] for _ in range(40)]
                    bias.append(np.mean(fake) - tilt)
                text += f" control bias {bias[0]:+.3f},{bias[1]:+.3f};"
            print(text)
