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
#     display_name: lace
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Analyse a saved fit
#
# This notebook reconstructs an analysis from its YAML configuration and uses
# the maximum-likelihood point saved in `fitter_results.npy`. The YAML file
# must describe the fit being inspected: the saved results do not contain the
# complete analysis configuration.

# %%
# %load_ext autoreload
# %autoreload 2

from pathlib import Path

import numpy as np

from cup1d import Analysis, Args
from cup1d.utils.utils import get_path_repo


# %% [markdown]
# ## Select the configuration and saved fit
#
# Set `fit_directory` to the directory containing `fitter_results.npy`. The
# default points to the CM2026 baseline configuration and to the standard DR1
# QMLE3 global fit. Change both settings together when inspecting a variation.

# %%
repository_path = Path(get_path_repo("cup1d"))
config_path = repository_path / "configs" / "cm2026" / "cm2026_base.yaml"

fit_directory = Path(
    "/home/jchaves/Proyectos/projects/lya/data/out_DESI_DR1/"
    "DESIY1_QMLE3/global_opt/CH24_mpgcen_gpr/chain_7"
)
results_path = fit_directory / "fitter_results.npy"

if not results_path.is_file():
    raise FileNotFoundError(
        f"Could not find {results_path}. Edit fit_directory in this cell."
    )


# %% [markdown]
# ## Reconstruct the analysis and load the maximum-likelihood point
#
# `mle_cube` is stored in the unit cube used by the likelihood. Evaluating its
# chi-squared again checks that the selected configuration matches the fit and
# makes the point available to the regular fitting interface.

# %%
# the DR1 best fit has emulator inputs outside the training hull at some
# redshifts: evaluate it there instead of rejecting it
args = Args.from_yaml(config_path, verbose=False, hull_reject=False)
analysis = Analysis(args, create_output=False)

# the saved unit cube refers to the priors of the run (they changed since):
# convert it with those priors, then to the unit cube of the current ones
from cup1d.postprocessing.chains.products import load_parameter_bounds

fit_results = np.load(results_path, allow_pickle=True).item()
names, bounds = load_parameter_bounds(fit_directory)
best_fit_parameters = {
    name: bounds[name][0] + (bounds[name][1] - bounds[name][0]) * cube
    for name, cube in zip(names, fit_results["fitter"]["mle_cube"])
}
mle_cube = np.array([analysis.fitter.value_in_cube(name, best_fit_parameters[name])
                     for name in analysis.like.free_params])
chi2 = analysis.like.get_chi2(best_fit_parameters)
analysis.fitter.set_mle(mle_cube, chi2)

print(f"chi2 = {chi2:.3f}")
print(f"number of free parameters = {len(analysis.like.free_params)}")


# %% [markdown]
# ## Inspect the fitted parameters
#
# The likelihood converts the unit-cube point into the physical parameter
# values used by the model.

# %%
for name, value in best_fit_parameters.items():
    print(f"{name:20s} = {value:g}")


# %% [markdown]
# ## Compare the best-fit model with the P1D measurements
#
# The residual-panel view is useful for locating redshift or wavenumber ranges
# that dominate the goodness of fit. No figures are saved unless a filename is
# explicitly supplied to the plotting method.

# %%
analysis.like.plot_p1d(best_fit_parameters, residuals=True, plot_panels=True, print_chi2=False)


# %% [markdown]
# ## Plot the fitted IGM history
#
# For a minimizer result we show the maximum-likelihood history. The plot also
# overlays Gaikwad et al. (2021) and Turner et al. (2024) mean-flux data as
# tau_eff, and the Gaikwad temperature measurements as sigma_T. To show
# posterior bands, see `figures_CM26/posterior_figures.py`.

# %%
from cup1d.postprocessing.minimizer import MinimizerPlotter

fig = MinimizerPlotter(analysis, label="Best fit").igm_histories(literature=True)


# %% [markdown]
# ## Inspect the covariance used by the likelihood
#
# This plot separates the statistical, systematic, and emulator contributions
# to the P1D covariance where they are available.

# %%
from cup1d.postprocessing.p1d.covariance import p1d_error_budget, plot_error_budget

fig = plot_error_budget(p1d_error_budget(analysis.like))

# %%
