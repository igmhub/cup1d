# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.5
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # DESI DR1 P1D: best-fit model with and without contaminants
#
# The observation model of the DR1 baseline is
# `P_obs = (C_HCD C_mul P_Lya + C_add) C_res`
# (the IC correction is off in the baseline). At the best fit of the current
# DR1-only baseline minimization, we evaluate the model on the likelihood's fine
# k grid term by term, build the variants below, and average them over the data
# bins exactly as the likelihood does. Only `full` includes the resolution
# systematic.
#
# | variant      | model                                  |
# |--------------|----------------------------------------|
# | `full`       | `(C_HCD C_mul P_Lya + C_add) C_res`    |
# | `metals_hcd` | `C_HCD C_mul P_Lya + C_add`            |
# | `metals`     | `C_mul P_Lya + C_add`                  |
# | `hcd`        | `C_HCD P_Lya`                          |
# | `clean`      | `P_Lya`                                |
#
# The measurement is stored unchanged, next to the models.

# %%
# %load_ext autoreload
# %autoreload 2

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import rcParams

import cup1d
from cup1d.inference.analysis import Analysis
from cup1d.likelihood import parameter as parameter_space
from cup1d.postprocessing.literature import dr1_output_root

rcParams["mathtext.fontset"] = "stix"
rcParams["font.family"] = "STIXGeneral"

# %% [markdown]
# ## Best fit of the DR1-only baseline minimization
#
# `Analysis.from_results` rebuilds the analysis with the frozen configuration of
# that fit (lace_mpg, DESIY1_QMLE3 only, `hull_reject: true`). The chi2 of
# today's code at the stored best fit must reproduce the stored one: a
# difference means the forward model or the covariance changed since the fit.

# %%
RESULTS = os.path.join(dr1_output_root(), "DESIY1_QMLE3", "global_opt", "lace_mpg", "chain_3",
                       "minimizer_results.npy")
print(f"best fit from {RESULTS}")
pip = Analysis.from_results(RESULTS)
fitter = pip.fitter
like = fitter.like
key = next(iter(like.data))
data = like.data[key]

best = {name: fitter.mle[name]["value"] for name in like.free_param_names}
chi2_stored = float(fitter.mle_chi2)
chi2_now = float(like.get_chi2(best))
print(f"chi2 stored by the minimizer: {chi2_stored:.3f}")
print(f"chi2 with today's code:       {chi2_now:.3f}  (difference {chi2_now - chi2_stored:+.3f})")
print(f"{sum(len(k) for k in data.k_ikms)} data points, {len(best)} free parameters")
print({name: round(fitter.get_mle_value(name), 4) for name in ("Delta2_star", "n_star")})  # blinded

# %%
# parameters close to their flat prior bounds
print(fitter.near_prior_bounds(text=True))

# %% [markdown]
# ## Model terms on the fine grid, then rebinned

# %%
# same parameter handling as Likelihood.get_p1d_kms (fiducial values of the
# free parameters not given, resolution only for data sets that have it)
point = dict(like.free_params)
point.update(best)
like_params = like._dataset_params(key, parameter_space.values_from_point(like.free_params, point))

rebin = like.Rebin_data
zs = np.atleast_1d(rebin.zs[key])
fine_p1d, terms = like.theory.get_p1d_kms(
    zs, rebin.k_ikms[key], like_params=like_params, k_ikms_emu=rebin.k_ikms_emu[key],
    return_blob=False, return_contaminants=True,
)


def assemble(term, variant):
    """One model variant on the fine grid of one redshift."""
    p_lya = term["IC_corr"] * term["p1d_emu_kms"]
    if variant == "full":
        return (term["C_HCD"] * term["C_mul_metals"] * p_lya + term["C_add_metals"]) * term["C_res"]
    if variant == "clean":
        return p_lya
    if variant == "hcd":
        return term["C_HCD"] * p_lya
    if variant == "metals":
        return term["C_mul_metals"] * p_lya + term["C_add_metals"]
    if variant == "metals_hcd":
        return term["C_HCD"] * term["C_mul_metals"] * p_lya + term["C_add_metals"]
    raise ValueError(variant)


VARIANTS = ["full", "metals_hcd", "metals", "hcd", "clean"]
model = {v: rebin.rebinning(key, [assemble(t, v) for t in terms]) for v in VARIANTS}

# the assembled full model must be the likelihood's model
reference = like.get_p1d_kms(best)[0][key]
max_diff = max(np.max(np.abs(m / r - 1)) for m, r in zip(model["full"], reference))
print(f"max relative difference with Likelihood.get_p1d_kms: {max_diff:.1e}")
assert max_diff < 1e-10

# %% [markdown]
# ## Save
#
# The shared file has only the power spectra and their k: the measurement and
# the model variants. Covariances and chi2 stay in memory, for the check figure.

# %%
out = {
    "z": np.asarray(data.z),
    "k_kms": data.k_ikms,
    "data_Pk_kms": data.P1D_kms,
    "cov_Pk_kms": data.cov_P1D_kms,
    "cov_total_Pk_kms": like.cov_P1D_kms[key],
    "chi2_stored": chi2_stored,
    "chi2_now": chi2_now,
}
for v in VARIANTS:
    out[f"model_{v}"] = model[v]

SHARED = ["z", "k_kms", "data_Pk_kms"] + [f"model_{v}" for v in VARIANTS]
shared = {name: out[name] for name in SHARED}
shared["README"] = (
    "DESI DR1 P1D and its best-fit model with and without contaminants. Lists with one array per "
    "redshift z: k_kms [s/km]; data_Pk_kms, the measured P1D [km/s]; model_<v>, the best-fit model "
    "[km/s] averaged over the data k bins, with v: full = (C_HCD C_mul P_Lya + C_add) C_res, "
    "metals_hcd = C_HCD C_mul P_Lya + C_add, metals = C_mul P_Lya + C_add, hcd = C_HCD P_Lya, "
    "clean = P_Lya (C_HCD: HCD; C_mul, C_add: metals; C_res: resolution, only in full)."
)

fname = os.path.join(os.path.dirname(cup1d.__path__[0]), "data", "dr1_p1d_uncontaminated.npy")
np.save(fname, shared)
print(fname, sorted(shared))

# %% [markdown]
# ## Figures
#
# Saved next to the data file (`data/dr1_p1d_*.{png,pdf}`), from `out` above.

# %%
fig_folder = os.path.dirname(fname)

MODELS_PLOT = {
    "full": ("best fit (all contaminants + resolution)", "k", "-"),
    "metals_hcd": ("metals + HCD", "C3", "-"),
    "metals": ("metals only", "C2", "-"),
    "hcd": ("HCD only", "C1", "-"),
    "clean": ("no contaminants", "C0", "-"),
}
nz = len(out["z"])
ncol = 3
nrow = int(np.ceil((nz + 1) / ncol))  # one extra panel for the legend


def panel_grid():
    fig, axes = plt.subplots(nrow, ncol, figsize=(4.2 * ncol, 2.9 * nrow), sharex=True)
    axes = axes.ravel()
    for ax in axes[nz:]:
        ax.axis("off")
    for ax in axes[nz - ncol: nz]:
        ax.tick_params(labelbottom=True)
        ax.set_xlabel(r"$k_\parallel\,[\mathrm{s\,km^{-1}}]$", fontsize=13)
    return fig, axes


def zlabel(ax, text):
    ax.text(0.04, 0.95, text, transform=ax.transAxes, fontsize=12, va="top",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1))


# %% [markdown]
# ### Data and the best-fit model with and without contaminants

# %%
fig, axes = panel_grid()
for iz in range(nz):
    ax = axes[iz]
    k = out["k_kms"][iz]
    err = np.sqrt(np.diag(out["cov_Pk_kms"][iz]))
    ax.errorbar(k, k * out["data_Pk_kms"][iz] / np.pi, k * err / np.pi, fmt="o", ms=2.5, lw=0.8,
                color="0.4", label="DESI DR1", zorder=1)
    for v, (label, color, ls) in MODELS_PLOT.items():
        ax.plot(k, k * out[f"model_{v}"][iz] / np.pi, color=color, ls=ls,
                lw=1.6 if v == "full" else 1.2, label=label, zorder=2)
    zlabel(ax, f"$z={out['z'][iz]:.1f}$")
    if iz % ncol == 0:
        ax.set_ylabel(r"$k_\parallel P_\mathrm{1D}/\pi$", fontsize=13)
handles, labels = axes[0].get_legend_handles_labels()
axes[nz].legend(handles, labels, loc="center", fontsize=12, frameon=False)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(fig_folder, f"dr1_p1d_uncontaminated.{ext}"), dpi=200)

# %% [markdown]
# ### Check: data against the best fit with every contaminant
#
# Residuals relative to the full best-fit model; points with the measurement
# errors, band with the likelihood errors (inflated, with emulator error). The
# chi2 per redshift uses the per-redshift blocks of the likelihood covariance;
# the total is the likelihood chi2 (full covariance, cross-redshift terms
# included), so the per-redshift values do not add up to it.

# %%
fig, axes = panel_grid()
for iz in range(nz):
    ax = axes[iz]
    k = out["k_kms"][iz]
    p, m, cov = out["data_Pk_kms"][iz], out["model_full"][iz], out["cov_total_Pk_kms"][iz]
    diff = p - m
    chi2 = diff @ np.linalg.solve(cov, diff)
    ax.axhline(0, color="k", lw=0.8)
    ax.fill_between(k, -np.sqrt(np.diag(cov)) / m, np.sqrt(np.diag(cov)) / m, color="0.85", lw=0)
    ax.errorbar(k, diff / m, np.sqrt(np.diag(out["cov_Pk_kms"][iz])) / m, fmt="o", ms=2, lw=0.8, color="k")
    zlabel(ax, f"$z={out['z'][iz]:.1f}$   " + rf"$\chi^2={chi2:.1f}\,/\,{len(k)}$")
    ax.set_ylim(-0.12, 0.12)
    if iz % ncol == 0:
        ax.set_ylabel(r"$P_\mathrm{data}/P_\mathrm{model}-1$", fontsize=13)
ndata = sum(len(k) for k in out["k_kms"])
axes[nz].text(0.5, 0.5, "DESI DR1 P1D vs best fit\n(all contaminants + resolution)\n\n"
              + rf"$\chi^2 = {out['chi2_now']:.1f}$ for {ndata} points" + "\n"
              + rf"(stored by the minimizer: ${out['chi2_stored']:.1f}$)" + "\n\n"
              + "points: measurement errors\nband: likelihood errors",
              ha="center", va="center", fontsize=12, transform=axes[nz].transAxes)
plt.tight_layout()
for ext in ("png", "pdf"):
    plt.savefig(os.path.join(fig_folder, f"dr1_p1d_bestfit_check.{ext}"), dpi=200)
