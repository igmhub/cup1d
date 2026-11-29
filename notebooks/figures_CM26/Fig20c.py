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
# # Figure 20c
#
# Best-fitting HCD model

# %%
# %load_ext autoreload
# %autoreload 2

import numpy as np

from cup1d.configuration.args import Args
from cup1d.inference.analysis import Analysis
from cup1d.postprocessing.chains.products import load_parameter_bounds
from cup1d.postprocessing.fit.igm import point_columns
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
# Fig. 20c: HCD correction by column-density class at z = 3
zstar = 3.0
iz = np.argmin(np.abs(data.z - zstar))
k_ikms = np.linspace(data.k_ikms[iz].min(), data.k_ikms[iz].max(), 500)
hcd = contaminants.hcd_contamination(like.theory.model_cont, draws.columns(), zstar, k_ikms)
fig = contaminants.plot_contamination(hcd, k_ikms, ylabel=r"$C_\mathrm{HCD}$", fontsize=20)

# %%
# the best fit of the chain alone (a chain of length one)
fit = np.load(folder / "fitter_results.npy", allow_pickle=True).item()
names, bounds = load_parameter_bounds(folder)
best = {name: bounds[name][0] + (bounds[name][1] - bounds[name][0]) * cube
        for name, cube in zip(names, fit["fitter"]["mle_cube"])}
hcd_best = contaminants.hcd_contamination(like.theory.model_cont, point_columns(best), zstar, k_ikms)

# %%
save_figure_data({"x": k_ikms, **quantiles(hcd), "best_fit": {k: v[0] for k, v in hcd_best.items()}},
                 "fig_20c.npy")
