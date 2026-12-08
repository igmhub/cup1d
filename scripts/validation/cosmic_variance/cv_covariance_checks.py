# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
#   kernelspec:
#     display_name: lace
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Cosmic-variance covariance of the Nyx and ACCEL2 mocks
#
# Nyx and ACCEL2 are single boxes (not fixed-and-paired like MPG), so their P1D carries the cosmic
# variance of the box, mostly in the first few line-of-sight modes, and shared by every redshift
# (same initial conditions). Evidence: nyx_central and nyx_seed (same cosmology and IGM) give
# n_star biased by about -2.4 and +2.3 sigma, and their average recovers it within 0.7 sigma.
#
# The mock smoothing is not linear, so the covariance is computed by Monte Carlo through the mock
# pipeline (`cv_covariance.py`):
#
# 1. **Noise-to-signal of the raw P1D, per box mode** (side L, transverse area A = L^2):
#    $\sigma^2[P_{1D}(k_\parallel)] = \frac{1}{A}\int \frac{d^2k_\perp}{(2\pi)^2} P_{3D}(k_\parallel, k_\perp)^2$,
#    with $P_{3D}$ ForestFlow's Arinyo model at the simulation cosmology and the IGM truth of
#    `igm_truth_nodes.py (notebook)` (fit at fixed cosmology). One curve (mean over snapshots) for all z.
# 2. **Realizations**: $P^{raw}_z(k)\,[1+\delta(k)]$, $\delta(k)\sim N(0, \sigma_{rel}(k))$ independent per mode,
#    the same for every snapshot.
# 3. **Pipeline**: snapshot replacement/average of the config, smoothing (CH24 + high-k blend),
#    interpolation to the data k (and z for ACCEL2) grids.
# 4. $C_{CV} = \mathrm{Cov}[P^{mock}/P^{mock}_0 - 1] \times P^{mock} P^{mock\,T}$, including the cross
#    terms between DR1 and the high-resolution mock of the same simulation.
#
# ```bash
# python scripts/validation/cosmic_variance/cv_covariance.py \
#     configs/mocks/nyx_central/DESIY1_QMLE3_forest_mpg_gp.yaml \
#     --igm_truth $SCRATCH/cv_igm_truth/nyx_central/igm_truth.json --igm_nodes <n> \
#     --n_real 1000 --out $SCRATCH/cv_covariance/nyx_central_DESIY1_QMLE3.npz
# ```

# %%
import os
import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.expandvars("$SCRATCH/cv_covariance_v2")
files = {name: os.path.join(ROOT, name + ".npz") for name in
         ["nyx_central_DESIY1_QMLE3", "nyx_seed_DESIY1_QMLE3"]}
cv = {name: dict(np.load(path, allow_pickle=True)) for name, path in files.items() if os.path.isfile(path)}
print(list(cv))

# %% [markdown]
# ## 1. Noise-to-signal of the raw simulation P1D per box mode

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for name, d in cv.items():
    k = d["k_box"]; ok = k > 0
    for i, z in enumerate(d["z_box"]):
        ax.plot(k[ok], d["rel_box"][i, ok], color="0.8", lw=0.8)
    ax.plot(k[ok], d["rel_common"][ok], lw=2,
            label=f"{name} (L = {float(d['L_Mpc']):.0f} Mpc), mean over z / sqrt({int(d['n_axes'])} axes)")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(0.04, 10)
ax.set_xlabel(r"$k_\parallel$ [1/Mpc]"); ax.set_ylabel(r"$\sigma / P_{1D}$ per mode"); ax.legend(fontsize=8);

# %% [markdown]
# ## 2. Are the three box axes independent?
#
# The archive P1D averages the three axes of the box. Per axis, the Gaussian prediction is
# $\sigma_{rel}$ per mode (grey curves above, per snapshot). If the axes are independent, (a) the
# scatter between the three axes of one box is $\sigma_{rel}$, (b) the per-axis seed - central
# difference scatters with $\sqrt{2}\,\sigma_{rel}$ and is uncorrelated between axes, and the
# axis-averaged P1D has $\sigma_{rel}/\sqrt{3}$ (`rel_common`, `--n_axes 3`).

# %%
from cup1d.p1ds.factory import _mock_archive
arch = _mock_archive("nyx")
d = next(iter(cv.values()))
per_axis = d["rel_box"][(d["z_box"] >= 2.15) & (d["z_box"] <= 4.25)].mean(axis=0)
nmode = 12
axes = {}
for e in arch.data:
    if (e["sim_label"] in ("nyx_central", "nyx_seed") and e.get("ind_rescaling") == 1
            and 2.15 <= e["z"] <= 4.25 and isinstance(e.get("ind_axis"), (int, np.integer))):
        axes.setdefault((e["sim_label"], round(e["z"], 2)), {})[e["ind_axis"]] = np.asarray(e["P1D_Mpc"])
scatter, pair_corr, pull_axis = [], [], []
for (sim, z), ax_p in axes.items():
    P = np.array([ax_p[a] for a in sorted(ax_p)])
    scatter.append(np.sqrt((P / P.mean(0) - 1).var(0, ddof=1))[1:nmode + 1] / per_axis[1:nmode + 1])
    if sim == "nyx_central" and ("nyx_seed", z) in axes:
        S = np.array([axes[("nyx_seed", z)][a] for a in sorted(ax_p)])
        D = (S / P - 1)[:, 1:21]
        pair_corr.append(np.corrcoef(D)[np.triu_indices(3, 1)])
        pull_axis.append(D[:, :nmode] / (np.sqrt(2) * per_axis[1:nmode + 1]))
scatter, pair_corr, pull_axis = map(np.array, (scatter, pair_corr, pull_axis))
print("(a) scatter between axes / sigma_rel, per mode:", np.round(np.sqrt((scatter**2).mean(0)), 2),
      " all:", np.round(np.sqrt((scatter**2).mean()), 2))
print("(b) per-axis (seed/central - 1) / (sqrt2 sigma_rel):", np.round(np.sqrt((pull_axis**2).mean()), 2))
print("    correlation between axis pairs (modes 1-20), mean over z:", np.round(pair_corr.mean(0), 2))

# %% [markdown]
# ## 3. Check against nyx_seed - nyx_central (raw, axis-averaged, per box mode)
#
# Two seeds of the same model: their relative difference per mode should scatter with
# $\sqrt{2}\,\sigma_{rel}/\sqrt{3}$ (`rel_common`).

# %%
import copy
from cup1d.p1ds.factory import replace_snapshots
cen = {round(r["z"], 2): r for r in arch.get_testing_data("nyx_central")}
seed = {round(r["z"], 2): r for r in replace_snapshots(copy.deepcopy(arch.get_testing_data("nyx_seed")), [3.8], fprint=lambda *a: None)}
d = next(iter(cv.values()))
k = d["k_box"]; nmode = 12
pull = []
for z in sorted(set(cen) & set(seed)):
    if not 2.2 <= z <= 4.2:
        continue
    diff = seed[z]["P1D_Mpc"] / cen[z]["P1D_Mpc"] - 1
    pull.append(diff[1:nmode + 1] / (np.sqrt(2) * d["rel_common"][1:nmode + 1]))
pull = np.array(pull)
print("rms of (seed/central - 1) / (sqrt2 sigma_rel) per mode (over z):", np.round(np.sqrt((pull**2).mean(0)), 2))
print("(snapshots share the phases, so the z values are not independent: about one draw per mode)")

# %% [markdown]
# ## 4. After the smoothing: errors on the data grid against the DR1 statistical errors
#
# Against the statistical errors only: the total DR1 errors have single bins with large
# systematic errors (e.g. z = 2.2, k = 0.0083 s/km: 6.5% against 1.6% statistical), which make
# the ratio jump.

# %%
for name, d in cv.items():
    z, k = d["full_zs"], d["full_k_ikms"]
    s_cv = np.sqrt(np.diag(d["cov"])); s_data = d["data_sigma_stat"]
    fig, ax = plt.subplots(figsize=(7, 4))
    for zz in np.unique(z)[::3]:
        m = np.isclose(z, zz)
        ax.plot(k[m], s_cv[m] / s_data[m], label=f"z = {zz:.1f}")
    ax.set_xlabel("k [s/km]"); ax.set_ylabel(r"$\sigma_{CV} / \sigma_{stat}$"); ax.set_title(name)
    ax.set_xscale("log"); ax.legend(fontsize=8)
    corr = d["cov_rel"] / np.sqrt(np.outer(np.diag(d["cov_rel"]), np.diag(d["cov_rel"])))
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ax.imshow(corr, vmin=-1, vmax=1, cmap="RdBu_r"); ax.set_title(f"{name}: correlation (z-major, then k)")

# %% [markdown]
# ## 5. Check after the smoothing: the two smoothed mocks
#
# The smoothed nyx_seed and nyx_central mocks on the same grid differ by one draw of
# $2\,C_{CV}$: $\chi^2 = \Delta^T (2 C_{CV})^{-1} \Delta$ should be about the number of
# independent modes involved (the matrix is nearly singular, so use the leading eigenmodes).

# %%
if len(cv) == 2:
    a, b = cv.values()
    delta = b["mock"] - a["mock"]
    C = a["cov"] + b["cov"]
    w, v = np.linalg.eigh(C)
    for n_modes in (5, 10, 20, 40):
        idx = np.argsort(w)[::-1][:n_modes]
        proj = v[:, idx].T @ delta
        print(f"leading {n_modes:3d} eigenmodes: chi2 = {np.sum(proj**2 / w[idx]):7.1f}")

# %% [markdown]
# ## Use
#
# Add the covariance to the data covariance of the mock with the YAML option
# `extra_cov_file: $SCRATCH/cv_covariance/<sim>_<data>.npz` (the npz keeps the data labels and
# sizes; with DR1 + hires the cross terms are kept and the likelihood is one joint chi2), then
# refit nyx_central, nyx_seed and accel2.
