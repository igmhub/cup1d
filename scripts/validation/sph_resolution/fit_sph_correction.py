"""SPH resolution correction of the MPG emulator from the Sherwood convergence test.

Bolton et al. 2017 (MNRAS 464, 897), Fig. A4 (``bolton17_figA4.png``): P1D of 40-1024 and 40-512
over 40-2048 (40 Mpc/h, P-Gadget3, tau_eff rescaled to a common mean flux). The curves are
digitized from the figure by pixel colour (``digitize()``: frames, zero lines and ticks give the
axes; one point per pixel column, median y), saved as ``dig_<z>_<red|blue>.npy`` (log10 k [s/km],
ratio - 1).

MPG (LaCE: 67.5 Mpc = 45.7 Mpc/h, 768^3: 59 kpc/h, M_gas ~2.7e6 Msun/h) lies between 40-1024 (39 kpc/h,
8.0e5) and 40-512 (78 kpc/h, 6.4e6): ln P(MPG)/P(2048) is interpolated between the two curves, weight
W = 0.59 toward 40-512 (log M_gas; 0.60 in log L/N). The target is S = ln[P(40-2048) / P(MPG)], fitted
on the analysis range only, -2.75 <= log10 k [s/km] <= -1.15 (DESI k_min to the hires k_max = 0.07 s/km;
z = 5 to -1.22, where the 40-512 curve leaves the figure), with

    S_i(k) = D_i + L_i / (1 + exp(-B_i (ln k - ln k_t,i))),  k in 1/Mpc,

fitted at each snapshot z_i = 2, 3, 4, 5 on its own (a quadratic in z of the parameters, as for the
ACCEL2 forms, fits the snapshots but overshoots between them: -70% at z = 4.6 against -43% at z = 5);
S(k, z) is interpolated linearly in z between the snapshots (``cup1d.theory.resolution_correction``,
form ``sherwood_sph``). At z = 2 the turnover lies beyond the range, so L and k_t are degenerate there;
only S inside the range matters.
s/km -> 1/Mpc with the Sherwood cosmology (Omega_m 0.308, h 0.678).

    python fit_sph_correction.py   (from this folder)
"""
import numpy as np
from scipy.optimize import least_squares
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

W = np.log(2.7e6 / 8.0e5) / np.log(6.4e6 / 8.0e5)  # 0.59, MPG between 40-1024 and 40-512
ZS = (2, 3, 4, 5)
LKMAX = {2: -1.15, 3: -1.15, 4: -1.15, 5: -1.22}  # analysis range: DESI k_min 0.0018 s/km to hires k_max 0.07 s/km


def dkms_dmpc(z, h=0.678, om=0.308):
    return 100 * h * np.sqrt(om * (1 + z) ** 3 + 1 - om) / (1 + z)


def target():
    out = {}
    for z in ZS:
        r1, r2 = np.load(f"dig_{z}_red.npy"), np.load(f"dig_{z}_blue.npy")
        lk = np.arange(-2.75, LKMAX[z] + 1e-9, 0.025)
        a = np.interp(lk, *r1[np.argsort(r1[:, 0])].T)
        b = np.interp(lk, *r2[np.argsort(r2[:, 0])].T)
        lnr = np.log1p(a) + W * (np.log1p(b) - np.log1p(a))  # ln P(MPG) / P(2048)
        out[z] = (10 ** lk * dkms_dmpc(z), -lnr, lk)
    return out


def model(p, k):
    D, lnL, lnkt, lnB = p
    return D + np.exp(lnL) / (1 + np.exp(-np.exp(lnB) * (np.log(k) - lnkt)))


def main():
    data = target()
    pars = {}
    for z, (k, s, _) in data.items():
        best = None
        for lkt in np.log([1.0, 2.0, 4.0, 8.0]):
            for lb in np.log([0.7, 1.5, 3.0]):
                r = least_squares(lambda p: model(p, k) - s, [0.0, np.log(0.3), lkt, lb], method="lm", max_nfev=20000)
                if best is None or r.cost < best.cost:
                    best = r
        pars[z] = best.x
    print("PARAMS = {" + ", ".join(f"{z}: [{', '.join(f'{v:.6f}' for v in pars[z])}]" for z in ZS) + "}  # D, ln L, ln k_t, ln B")
    fig, ax = plt.subplots(2, 4, figsize=(15, 6), gridspec_kw={"height_ratios": [3, 1]}, sharex="col")
    for j, (z, (k, s, lk)) in enumerate(data.items()):
        p = pars[z]; m = model(p, k)
        print(f"z={z}: rms {np.std(m - s):.4f}, max {np.max(abs(m - s)):.4f}; "
              f"exp(S) at k=1, 2, 3.5/Mpc: {np.round(np.exp(model(p, np.array([1., 2., 3.5]))), 3)}")
        ax[0, j].semilogx(k, np.exp(-s) - 1, "k.", ms=3, label="Sherwood, MPG resolution (interp. 1024-512)")
        ax[0, j].semilogx(k, np.exp(-m) - 1, "r-", label="fit: exp(-S) - 1")
        ax[0, j].axhline(0, color="0.6", lw=0.6); ax[0, j].set_title(f"z = {z}")
        ax[1, j].semilogx(k, m - s, "k-"); ax[1, j].axhline(0, color="0.6", lw=0.6)
        ax[1, j].set_xlabel("k [1/Mpc]")
    ax[0, 0].set_ylabel("P(MPG) / P(40-2048) - 1"); ax[1, 0].set_ylabel("fit - data (ln)")
    ax[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig("sph_correction_fit.png", dpi=110)
    np.savez("sph_correction_fit.npz", z=np.array(ZS), params=np.array([pars[z] for z in ZS]), w=W)


if __name__ == "__main__":
    main()
