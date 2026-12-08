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
# # IGM truth of non-MPG mocks (Nyx, ACCEL2)
#
# T0, gamma and kF measured in a simulation run with another code need not mean the same as in
# ForestFlow's MPG training suite. As the IGM truth of these mocks we take the best fit of the
# (smoothed) mock with the **cosmology fixed** to the simulation's, **contaminants and systematics
# fixed** to their null values, and only the IGM histories (`tau_eff`, `sigT_kms`, `gamma`, `kF_kms`,
# the same number of linear-interpolation nodes each) free.
#
# The fits are run by `igm_truth.py` (one JSON per simulation):
#
# ```bash
# python scripts/validation/cosmic_variance/igm_truth.py \
#     configs/mocks/nyx_central/DESIY1_QMLE3_forest_mpg_gp.yaml \
#     --nodes 2 3 4 5 6 8 11 --path_out $SCRATCH/cv_igm_truth/nyx_central
# ```
#
# The mocks are noiseless, so the absolute chi2 probability is ~1 for any node count; what
# selects the node count is whether adding nodes still lowers chi2 significantly: the
# probability of the chi2 drop, Delta chi2 ~ chi2(Delta n_free), between consecutive node counts.

# %%
import json, os
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2 as chi2_dist

ROOT = os.path.expandvars("$SCRATCH/cv_igm_truth")
SIMS = ["nyx_central", "nyx_seed"]
runs = {}
for sim in SIMS:
    path = os.path.join(ROOT, sim, "igm_truth.json")
    if os.path.isfile(path):
        runs[sim] = json.load(open(path))
print({sim: [f["n_nodes"] for f in r["fits"]] for sim, r in runs.items()})

# %% [markdown]
# ## chi2 against the number of IGM nodes

# %%
for sim, r in runs.items():
    print(f"== {sim}  ({r['config']})")
    print(" nodes  n_free    chi2   dof   prob(chi2)   dchi2  dn   prob(dchi2)")
    prev = None
    for f in r["fits"]:
        line = f"{f['n_nodes']:6d} {f['n_free']:7d} {f['chi2']:7.2f} {f['dof']:5d} {f['prob']:11.3g}"
        if prev is not None:
            dchi2, dn = prev["chi2"] - f["chi2"], f["n_free"] - prev["n_free"]
            line += f" {dchi2:7.2f} {dn:3d} {chi2_dist.sf(dchi2, dn):12.3g}"
        print(line)
        prev = f
    for note in r.get("simulation_notes", []):
        print("  note:", note)

fig, ax = plt.subplots(figsize=(6, 4))
for sim, r in runs.items():
    ax.plot([f["n_nodes"] for f in r["fits"]], [f["chi2"] for f in r["fits"]], "o-", label=sim)
ax.set_xlabel("IGM nodes per history"); ax.set_ylabel(r"$\chi^2$ (cosmology fixed)")
ax.set_yscale("log"); ax.legend();

# %% [markdown]
# ## Best-fit IGM histories against the values measured in the simulation

# %%
QUANTITIES = [("mF", r"$\bar F$"), ("T0", r"$T_0$ [$10^4$ K]"), ("gamma", r"$\gamma$"), ("kF_kms", r"$k_F$ [s/km]")]
for sim, r in runs.items():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    sim_igm = {k: np.asarray(v, dtype=float) for k, v in r["simulation"].items()}
    for ax, (q, label) in zip(axes.ravel(), QUANTITIES):
        if q in sim_igm and np.isfinite(sim_igm[q]).any():
            ok = np.isfinite(sim_igm[q]) & (sim_igm[q] != 0)
            ax.plot(sim_igm["z"][ok], sim_igm[q][ok], "ko", label="simulation")
        for f in r["fits"]:
            ax.plot(f["z"], f["best_fit"][q], "-", label=f"{f['n_nodes']} nodes")
        ax.set_ylabel(label)
    for ax in axes[-1]:
        ax.set_xlabel("z"); ax.set_xlim(2.1, 4.3)
    axes[0, 0].legend(fontsize=8); fig.suptitle(sim); fig.tight_layout()

# %% [markdown]
# ## Choice
#
# Pick the smallest node count beyond which the chi2 drop is no longer significant
# (prob(dchi2) > ~0.05); its best fit is the IGM truth of the mock (and the IGM input of the
# cosmic-variance covariance, `cv_covariance_checks.py (notebook)`). nyx_seed should agree with nyx_central.
