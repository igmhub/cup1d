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
# # Figure 20ab
#
# Best-fitting metal models

# %%
# %load_ext autoreload
# %autoreload 2

import numpy as np

from cup1d.configuration.args import Args
from cup1d.inference.analysis import Analysis
from cup1d.postprocessing.io import save_figure_data
from cup1d.postprocessing.literature import dr1_chain_directory
from cup1d.postprocessing.posterior import PosteriorSamples
from cup1d.postprocessing.posterior import contaminants
from cup1d.postprocessing.posterior.stats import weighted_quantile

# %%
args = Args.from_baseline()
pip = Analysis(args, create_output=False)
like = pip.fitter.like
data = next(iter(like.data.values()))

# %%
# my local machine
folder = dr1_chain_directory()
# nersc
# folder = "/global/cfs/cdirs/desi/users/jjchaves/P1D_results/DESI_DR1/chain/"

draws = PosteriorSamples.from_cup1d_folder(folder, thin=2).subsample(5000, seed=0)


def quantiles(components):
    """16/50/84 per cent of every component, shape (3, nk)."""
    return {label: np.array([weighted_quantile(v[:, j], [0.16, 0.5, 0.84]) for j in range(v.shape[1])]).T
            for label, v in components.items()}


# %%
# Fig. 20a: multiplicative silicon terms at z = 3
zstar = 3.0
iz = np.argmin(np.abs(data.z - zstar))
k_ikms = np.linspace(data.k_ikms[iz].min(), data.k_ikms[iz].max(), 500)
metals = contaminants.metal_contamination(like.theory.model_cont, like.theory.model_igm,
                                          draws.columns(), zstar, k_ikms)
metals.pop("SiII-SiII (additive)", None)
fig = contaminants.plot_contamination(metals, k_ikms, ylabel=r"$C_\mathrm{metal}$", stacked=True,
                                      fontsize=20)

# %%
save_figure_data({"x": k_ikms, **quantiles(metals)}, "fig_20a.npy")

# %%
# Fig. 20b: additive SiII-SiII term at several redshifts
add = {}
for z in (2.2, 2.8, 3.4, 4.0):
    add[f"$z=${z}"] = contaminants.metal_contamination(
        like.theory.model_cont, like.theory.model_igm, draws.columns(), z, k_ikms)["SiII-SiII (additive)"]
fig = contaminants.plot_contamination(add, k_ikms, ylabel=r"$P_\mathrm{SiII-SiII}\,[\mathrm{km\,s^{-1}}]$",
                                      reference=0, fontsize=20)

# %%
save_figure_data({"x": k_ikms, **quantiles(add)}, "fig_20b.npy")
