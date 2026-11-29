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
# # Figure 19
#
# Best-fitting constraints on IGM parameters

# %%
from pathlib import Path

import numpy as np

from cup1d.configuration.args import Args
from cup1d.inference.analysis import Analysis
from cup1d.postprocessing.chains.products import load_parameter_bounds
from cup1d.postprocessing.fit.igm import (
    igm_at_point, igm_histories_from_chain, igm_nodes, igm_prior_envelope, igm_summary_table,
)
from cup1d.postprocessing.io import save_figure_data
from cup1d.postprocessing.literature import dr1_output_root
from cup1d.postprocessing.posterior import PosteriorSamples
from cup1d.postprocessing.posterior.histories import plot_igm_histories
from cup1d.postprocessing.tables.igm import format_igm_table
from cup1d.utils.utils import get_path_repo

# %
# my local machine
folder = dr1_output_root() / "DESIY1_QMLE3" / "global_opt" / "CH24_mpgcen_gpr" / "chain_7"
args = Args.from_baseline()
pip = Analysis(args, create_output=False)
like = pip.fitter.like
igm = like.theory.model_igm
data = next(iter(like.data.values()))

samples = PosteriorSamples.from_cup1d_folder(folder, thin=2)
# best fit of the chain: unit cube of the chain's priors -> physical values
fit = np.load(folder / "fitter_results.npy", allow_pickle=True).item()
names, bounds = load_parameter_bounds(folder)
best = {name: bounds[name][0] + (bounds[name][1] - bounds[name][0]) * cube
        for name, cube in zip(names, fit["fitter"]["mle_cube"])}

# %
quantities = ("mF", "T0", "gamma")
z = np.linspace(data.z.min(), data.z.max(), 100)
bands = igm_histories_from_chain(igm, samples, z, n_draws=20000)
best_igm = igm_at_point(igm, best, z)
extra = {r"IGM $n_z=6$": np.load(Path(get_path_repo("cup1d")) / "data" / "tutorials" / "data" / "more_igm_data.npy",
                              allow_pickle=True).item()}
extra = {k: {"z": v["z"], **{q: v[q][1] for q in quantities}} for k, v in extra.items()}
fig = plot_igm_histories(
    bands, z, quantities=quantities, layout="column", levels=((0.16, 0.84), (0.05, 0.95)),
    label=None, best_fit=best_igm, best_fit_label="Baseline",
    best_fit_nodes=igm_nodes(best_igm, z, args.fid_igm, quantities),
    prior_envelope=igm_prior_envelope(like, z), prior_label="mpg-central", extra=extra,
    ylims={"mF": (0.35, 0.9), "T0": (0.0, 3.2), "gamma": (0.8, 2.2)}, fontsize=20,
)
# fig.savefig("figs/IGM_histories.pdf")

# %
table = igm_summary_table(igm_histories_from_chain(igm, samples, data.z, n_draws=20000), data.z)
print(format_igm_table(table))

# %
figure_data = {"z": z, "best_fit": {q: best_igm[q][0] for q in quantities},
               "bands_5_16_84_95": igm_summary_table(bands, z, quantities, quantiles=(0.05, 0.16, 0.84, 0.95)),
               "table": table}
save_figure_data(figure_data, "fig_19.npy")
