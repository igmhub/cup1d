"""Was n_s applied twice in the initial conditions of the Nyx simulations? Test with their stored matter power spectra.

    python scripts/validation/nyx_tilt/matter_power_tilt.py [--z 5.4]

Claim of a collaborator (2026-12-23): the ICs hold T-table x k^(n_s - 1), i.e. an effective tilt 2 n_s - 1 at the same sigma8.
For every simulation, the measured P_matter(k) is divided by the CAMB (HMcode) prediction with its nominal cosmology. The
random phases are common to the suite, so ln(ratio) = noise(k) + f(k, n_s), with f = 0 if n_s was applied once, and a tilt
of (n_s - 1) if twice. Regression of the slope of ln(ratio) on n_s - 1 over the suite: 0 (once) or 1 (twice).
Writes $SCRATCH/pressure_recovery/analysis/nyx_tilt.{png,json}.
"""
import argparse
import json
import os
from pathlib import Path

import camb
import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from lace.configuration import NYX_FILE_STEM, get_nyx_path

parser = argparse.ArgumentParser()
parser.add_argument("--z", type=float, default=5.4)
z = parser.parse_args().z
out = Path(os.environ["SCRATCH"]) / "pressure_recovery" / "analysis"
cosmo = np.load(os.path.join(get_nyx_path(), f"nyx_emu_cosmo_{NYX_FILE_STEM}.npy"), allow_pickle=True)
cosmo = cosmo.item() if cosmo.ndim == 0 else {c["sim_label"]: c for c in cosmo}
OMBH2 = 0.0224  # not stored in the archive; checked through sigma8


def model(c, tilt):
    """k [1/Mpc] and P(k, z) [Mpc^3] at the sigma8 of the nominal cosmology, with primordial tilt n_s or 2 n_s - 1."""
    def run(ns, amplitude, redshifts):
        p = camb.set_params(H0=c["H0"], ombh2=c["ombh2"], omch2=c["omch2"], mnu=c.get("mnu", 0.0), omk=0, ns=ns, As=amplitude,
                            tau=0.06, WantTransfer=True, lmax=100, kmax=30, redshifts=redshifts, halofit_version="mead2020",
                            NonLinear=camb.model.NonLinear_both)
        return camb.get_results(p)
    s8 = run(c["ns"], c["As"], [0.0]).get_sigma8_0()
    ns, amplitude = c["ns"], c["As"]
    if tilt == "twice":
        ns = 2 * c["ns"] - 1
        amplitude *= (s8 / run(ns, amplitude, [0.0]).get_sigma8_0()) ** 2
    r = run(ns, amplitude, [z])
    k, _, p = r.get_nonlinear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    kl, _, pl = r.get_linear_matter_power_spectrum(hubble_units=False, k_hunit=False)
    return k, p[0], kl, pl[0], s8


h = h5py.File(os.path.join(get_nyx_path(), NYX_FILE_STEM + ".hdf5"))
rows = {}
for s in sorted(h, key=lambda x: (len(x), x)):
    path = f"{s}/redshift_{z}/full_box_stats/matter power/all matter"
    if path not in h or s.startswith(("wdm", "bar_ic")):
        continue
    c = next((v for k, v in cosmo.items() if k == s or (s == "fiducial" and k == "nyx_central")
              or (s.startswith("cosmo_grid_") and k == "nyx_" + s[11:])), None)
    if c is None:
        print("no cosmology for", s)
        continue
    c = c["cosmo_params"]
    c = {"ns": float(c["n_s"]), "As": float(c["A_s"]), "H0": float(c["H_0"]), "ombh2": OMBH2, "omch2": float(c["omega_m"]) - OMBH2}
    d = h[path][()]
    row = {"ns": c["ns"], "k": d["k"]}
    for tilt in ("once", "twice"):
        k, p, kl, pl, s8 = model(c, tilt)
        row[tilt] = np.log(d["Pk3d"] / np.exp(np.interp(np.log(d["k"]), np.log(k), np.log(p))))
        row[tilt + "_linear"] = np.log(d["Pk3d"] / np.exp(np.interp(np.log(d["k"]), np.log(kl), np.log(pl))))
    row["sigma8"], row["sigma8_archive"] = float(s8), float(h[s].attrs["sigma8"])
    rows[s] = row
names = list(rows)
print("sigma8 CAMB / archive - 1:", np.round([rows[s]["sigma8"] / rows[s]["sigma8_archive"] - 1 for s in names], 4))
tilt = np.array([rows[s]["ns"] for s in names]) - 1
result = {"z": z, "sims": names, "ns": (tilt + 1).tolist(), "sigma8": [(rows[s]["sigma8"], rows[s]["sigma8_archive"]) for s in names]}
for kmin, kmax in ((0.1, 1.0), (0.1, 2.0), (0.3, 3.0)):
    for key in ("once", "twice", "once_linear", "twice_linear"):
        slope = []
        for s in names:
            k = rows[s]["k"]
            use = (k > kmin) & (k < kmax)
            slope.append(np.polyfit(np.log(k[use]), rows[s][key][use], 1)[0])
        slope = np.array(slope)
        grid = np.array([s != "fiducial" for s in names])
        a, b = np.polyfit(tilt[grid], slope[grid], 1)
        scatter = np.std(slope[grid] - a * tilt[grid] - b, ddof=2)
        error = scatter / np.sqrt(((tilt[grid] - tilt[grid].mean()) ** 2).sum())
        fid = float(slope[~grid][0] - b) if (~grid).any() else None
        result[f"{key} {kmin}-{kmax}"] = {"coefficient": a, "error": error, "intercept": b, "scatter": scatter,
                                          "fiducial": fid, "slopes": slope.tolist()}
        print(f"k {kmin}-{kmax}/Mpc, {key:13s}: d(slope)/d(n_s) = {a:+.3f} +- {error:.3f}; scatter {scatter:.4f}; fiducial minus "
              f"intercept {fid if fid is None else round(fid, 4)} ")
(out / f"nyx_tilt_z{z}.json").write_text(json.dumps(result))

fig, axes = plt.subplots(1, 3, figsize=(20, 6))
common = np.mean([rows[s]["twice"] for s in names], axis=0)
colors = plt.cm.coolwarm((tilt - tilt.min()) / np.ptp(tilt))
for ax, key, title in ((axes[0], "once", "n_s once (archive)"), (axes[1], "twice", "n_s twice (claim)")):
    for s, color in zip(names, colors):
        k = rows[s]["k"]
        ax.semilogx(k, rows[s][key] - common, color=color, lw=3 if s == "fiducial" else 1.5, ls="--" if s == "fiducial" else "-")
    ax.set(xlim=(0.06, 5), ylim=(-0.5, 0.5), xlabel="k [1/Mpc]", title=title)
    ax.axhline(0, color="k", lw=0.8)
axes[0].set_ylabel("ln(P measured / P expected), common phases removed")
res = result["once 0.1-2.0"]
axes[2].plot(tilt + 1, np.array(res["slopes"]) - res["intercept"], "o", ms=8)
x = np.array([tilt.min(), tilt.max()])
axes[2].plot(x + 1, 0 * x, "k", label="n_s once")
axes[2].plot(x + 1, x, "r--", label="n_s twice")
axes[2].set(xlabel="nominal n_s", ylabel="slope of ln(measured / expected), 0.1 < k < 2 / Mpc")
axes[2].legend()
fig.tight_layout()
fig.savefig(out / f"nyx_tilt_z{z}.png", dpi=110)
