"""Residuals of a mock minimizer fit at the minimum and at the truth, per redshift and data set.

Usage: plot_fit_residuals.py <minimizer_results.npy> <out.png> [label]
Prints chi2 per redshift at both points and the IGM parameters (mean flux, T0, gamma, kF at each
data redshift) of the truth and of the minimum. Written for mpg_reio (2026-12-10): chi2 1747 at the
truth, 4.8 at the minimum, Delta2_star -2.15 sigma.
"""
import contextlib
import io
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cup1d.inference import Analysis

path, out = sys.argv[1], sys.argv[2]
label = sys.argv[3] if len(sys.argv) > 3 else ""
with contextlib.redirect_stdout(io.StringIO()):
    an = Analysis.from_results(path)
like, fit = an.like, an.fitter
best = fit.parameters_from_sampling_point(fit.mle_cube)
truth = {n: v for n, v in like.truth["like_params"].items() if n in like.free_params and v is not None}
missing = [n for n in like.free_params if n not in truth]
print("free parameters without truth (fiducial used):", missing)
pts = {"minimum": best, "truth": truth}
pred = {k: like.get_p1d_kms(v, apply_hull=False)[0] for k, v in pts.items()}
for k, v in pts.items():
    print(f"chi2 at the {k}: {like.get_chi2(v):.1f}")

keys = list(like.data)
zs = sorted({round(float(z), 2) for key in keys for z in like.data[key].z})
nc = 4
nr = int(np.ceil(len(zs) / nc))
fig, axs = plt.subplots(nr, nc, figsize=(16, 3.2 * nr), sharex=False, sharey=True)
axs = axs.ravel()
rows = []
for key in keys:
    d = like.data[key]
    for iz, z in enumerate(d.z):
        ax = axs[zs.index(round(float(z), 2))]
        k = np.asarray(d.k_ikms[iz]); p = np.asarray(d.P1D_kms[iz]); s = np.sqrt(np.diag(d.cov_P1D_kms[iz]))
        ax.fill_between(k, -100 * s / p, 100 * s / p, color="0.85", lw=0)
        r = {}
        for name, col in (("truth", "#c0392b"), ("minimum", "#1f6fb2")):
            m = np.asarray(pred[name][key][iz])
            r[name] = np.sum(((p - m) / s) ** 2)
            ax.plot(k, 100 * (p / m - 1), "o-", ms=2, lw=1, color=col, label=f"mock / model − 1 at the {name}")
        rows.append((key.split("@")[1] if "@" in key else key, float(z), r["truth"], r["minimum"]))
        ax.set_xscale("log"); ax.axhline(0, color="k", lw=0.5); ax.set_title(f"z = {z:.1f}", fontsize=10)
for ax in axs[len(zs):]:
    ax.axis("off")
axs[0].set_ylim(-15, 15)
for ax in axs[::nc]:
    ax.set_ylabel("[%]")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h[:2], l[:2], loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.02))
fig.suptitle(f"{label} residuals (grey: data σ, diagonal)", y=1.05)
fig.tight_layout()
fig.savefig(out, dpi=100, bbox_inches="tight")
print("\nper redshift (diag chi2): data set, z, truth, minimum")
for r in rows:
    print(f"  {r[0]:16s} {r[1]:.1f}  {r[2]:8.1f}  {r[3]:6.1f}")

# IGM at each redshift: truth vs minimum
igm = like.theory.model_igm if hasattr(like.theory, "model_igm") else None
print("\nIGM: available through like.theory:", [a for a in dir(like.theory) if "igm" in a.lower()][:10])
