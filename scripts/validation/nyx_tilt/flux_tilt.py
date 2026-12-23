"""Extra tilt of the linear power of Nyx boxes from their 3D flux power (for boxes without stored matter power).

    python scripts/validation/nyx_tilt/flux_tilt.py

Fit per box and redshift: P_F(k, mu) = b^2 (1 + beta mu^2)^2 P_lin(k) (k / 0.7 Mpc^-1)^d D_NL(k, mu) (Arinyo-i-Prats 2015),
with d free: d = 0 if n_s entered the ICs once, d = n_s - 1 if twice. d is partly degenerate with the nonlinear terms and
with the random phases, so the method is calibrated on the hypercube (one set of phases, n_s from 0.86 to 1.10; the matter
power says 'twice' there). Also the P1D ratios of the boxes with n_s = 0.96 (ACCEL2 has nothing else).
"""
import os
import sys

import camb
import h5py
import numpy as np
from joblib import Parallel, delayed
from lace.configuration import NYX_FILE_STEM, get_nyx_path
from scipy.optimize import least_squares

FILE = os.path.join(get_nyx_path(), NYX_FILE_STEM + ".hdf5")
ZS = (2.4, 2.8, 3.0, 3.2)
NAME = {"fiducial": "nyx_central", "Nyx_fid_rseed": "nyx_seed", "CGAN_4096_base": "nyx_cgan_base"}
cosmo = np.load(os.path.join(get_nyx_path(), f"nyx_emu_cosmo_{NYX_FILE_STEM}.npy"), allow_pickle=True)
cosmo = {c["sim_label"]: c for c in cosmo} if cosmo.ndim else cosmo.item()


def flux(h, sim, z):
    for scaling in ("rescale_Fbar_fiducial", "native_parameters"):
        g = h.get(f"{sim}/redshift_{z}/{scaling}")
        if g is None:
            continue
        if "3d power kmu" in g:
            tables = [g["3d power kmu/default binning"][()]]
        elif "individual_axes" in g and "3d power kmu" in g["individual_axes/x"]:
            tables = [g[f"individual_axes/{a}/3d power kmu/default binning"][()] for a in "xyz"]
        else:
            continue
        d = tables[0]
        return d["k"], d["mu"], d["N"], np.mean([t["Pkmu"] for t in tables], axis=0)
    return None


def fit(sim, z, kmax):
    with h5py.File(FILE) as h:
        found = flux(h, sim, z)
    if found is None:
        return sim, z, None
    c = cosmo[NAME.get(sim, "nyx_" + sim[11:])]["cosmo_params"]
    h0, om = float(c["H_0"]), float(c["Omega_m"]) * (float(c["H_0"]) / 100) ** 2
    p = camb.set_params(H0=h0, ombh2=0.0224, omch2=om - 0.0224, mnu=0, ns=float(c["n_s"]), As=float(c["A_s"]), tau=0.06, lmax=100,
                        WantTransfer=True, kmax=20, redshifts=[z])
    kl, _, pl = camb.get_results(p).get_linear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    k, mu, n, pf = found
    use = (n > 0) & np.isfinite(k) & (k < kmax) & (pf > 0)
    k, mu, n, pf = k[use], mu[use], n[use], pf[use]
    plin = np.exp(np.interp(np.log(k), np.log(kl), np.log(pl[0])))
    d2 = k**3 * plin / (2 * np.pi**2)
    error = np.sqrt(2 / n + 0.02**2)

    def residual(x):
        b, beta, q1, kv, av, bv, kp, tilt = x
        lnd = q1 * d2 * (1 - (k / kv) ** av * mu**bv) - (k / kp) ** 2
        return (np.log(b**2 * (1 + beta * mu**2) ** 2 * plin) + lnd + tilt * np.log(k / 0.7) - np.log(pf)) / error

    low, high = [0.02, 0.3, -1, 0.2, 0.1, 0.5, 3, -0.6], [0.6, 4, 3, 30, 2, 3, 60, 0.6]
    best = min((least_squares(residual, [0.12, 1.5, q, 1.0, 0.5, 1.6, kp, t], bounds=(low, high), x_scale=[0.1, 1, 0.5, 1, 0.5, 1, 10, 0.1])
                for q in (0.3, 0.8) for kp in (10, 20) for t in (0.0, 0.05)), key=lambda r: r.cost)
    cov = np.linalg.pinv(best.jac.T @ best.jac)
    return sim, z, (float(best.x[-1]), float(np.sqrt(cov[-1, -1])), 2 * best.cost, len(k), float(c["n_s"]) - 1)


if __name__ == "__main__":
    grid = [f"cosmo_grid_{i}" for i in range(18) if i != 14]
    sims = grid + list(NAME)
    for kmax in (2.0, 4.0):
        out = Parallel(12)(delayed(fit)(s, z, kmax) for s in sims for z in ZS)
        mean = {s: np.array([r[2] for r in out if r[0] == s and r[2] is not None]) for s in sims}
        mean = {s: v.mean(0) for s, v in mean.items() if len(v)}
        x, y = np.array([(mean[s][4], mean[s][0]) for s in grid if s in mean]).T
        a, b = np.polyfit(x, y, 1)
        r = np.std(y - a * x - b, ddof=2)
        print(f"kmax {kmax}: hypercube d = {b:+.4f} + ({a:.3f} +- {r / np.sqrt(((x - x.mean())**2).sum()):.3f}) (n_s - 1), scatter {r:.4f}")
        for s in NAME:
            if s in mean:
                v = mean[s]
                print(f"   {NAME[s]:14s} d = {v[0]:+.4f} (stat {v[1]:.4f}), minus hypercube phases offset {v[0] - b:+.4f}; "
                      f"twice {v[4]:+.4f}, once 0; chi2/n {v[2]:.0f}/{v[3]:.0f}")
    sys.stdout.flush()
    with h5py.File(FILE) as h:  # 1D power ratios at the closest mean flux
        z = 3.0
        get = lambda s, g: (h[f"{s}/redshift_{z}/{g}"].attrs.get("Fbar"), h[f"{s}/redshift_{z}/{g}/1d power"][()])
        a, b, v, f = (get(*x) for x in (("ACCEL2_6144_160", "native_parameters"), ("CGAN_4096_base", "native_parameters"),
                                        ("CGAN_4096_val", "native_parameters"), ("fiducial", "rescale_Fbar_fiducial")))
        ks = np.geomspace(0.12, 6, 14)
        smooth = lambda d: np.array([np.log(d["Pk1d"][(d["k"] > q / 1.16) & (d["k"] < q * 1.16)]).mean() for q in ks])
        print("mean flux: accel2, cgan_base, cgan_val, central:", a[0], b[0], v[0], f[0])
        print("k          ", np.round(ks, 2))
        for name, one, two in (("accel2/cgan_base", a, b), ("cgan_val/cgan_base", v, b), ("cgan_base/central", b, f)):
            print(f"{name:18s}", np.round(np.exp(smooth(one[1]) - smooth(two[1])), 3))
