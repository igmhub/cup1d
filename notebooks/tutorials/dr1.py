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
# # Tutorial for DR1 data

# %%
# %load_ext autoreload
# %autoreload 2

from copy import deepcopy

import numpy as np
import os, sys
import matplotlib.pyplot as plt
from cup1d import Analysis, Args
from cup1d.utils.utils import get_path_repo


# %% [markdown]
# ## Load P1D measurements and set likelihood

# %%
config_file = os.path.join(
    get_path_repo("cup1d"), "configs", "cm2026", "cm2026_base.yaml"
)
args = Args.from_yaml(config_file, verbose=False)
analysis = Analysis(args)

# %% [markdown]
# ## Plot P1D data 
#
# Get parameters from a point of the parameter space close to the best fit

# %%
initial_point = analysis.fitter.initial_parameters()
analysis.fitter.get_chi2(initial_point)

# %% [markdown]
# Plot model for these parameters

# %%
analysis.like.plot_p1d(initial_point)

# %% [markdown]
# #### If you want to extract the data

# %%
# measurements in z bins (no correlation between z bins)
key = list(analysis.data.keys())[0]

k_ikms = analysis.data[key].k_ikms
P1D_kms = analysis.data[key].P1D_kms
cov_P1D_kms = analysis.like.cov_P1D_kms[key]
print(len(k_ikms), len(P1D_kms), len(cov_P1D_kms))
print(k_ikms[0].shape, P1D_kms[0].shape, cov_P1D_kms[0].shape)

# %%
# measurements in full array (correlation between z bins)
k_ikms = analysis.data[key].full_k_ikms
P1D_kms = analysis.data[key].full_P1D_kms
cov_P1D_kms = analysis.like.full_cov_P1D_kms[key]
print(k_ikms.shape, P1D_kms.shape, cov_P1D_kms.shape)

# %% [markdown]
# #### Components of the covariance matrix

# %%
from cup1d.postprocessing.p1d.covariance import p1d_error_budget, plot_error_budget

fig = plot_error_budget(p1d_error_budget(analysis.like))

# %%
# access the components of the covariance matrix
key = list(analysis.data.keys())[0]

## stat + sys + emu
cov_P1D_kms_tot = analysis.like.cov_P1D_kms[key]
## stat
cov_P1D_kms_stat = analysis.data[key].cov_stat_P1D_kms
## syst
cov_P1D_kms_syst = []
for ii in range(len(cov_P1D_kms_stat)):
    cov_P1D_kms_syst.append(analysis.data[key].cov_P1D_kms[ii] - cov_P1D_kms_stat[ii])
## emu
cov_P1D_kms_emu = analysis.like.cov_emu_P1D_kms[key]

print(
    len(cov_P1D_kms_tot), len(cov_P1D_kms_stat), len(cov_P1D_kms_syst), len(cov_P1D_kms_emu)
)

# %% [markdown]
# ### Get predictions from the model

# %%
# list of model parameters

for par, parameter in initial_point.items():
    print(
        par,
        f"{parameter['value']:.4e}",
        f"{parameter['min_value']:.4e}",
        f"{parameter['max_value']:.4e}",
    )

# %% [markdown]
# #### Evaluate the model for some input parameters

# %%
# evaluate model for the initial value of the input parameters
zs = analysis.data[key].z
k_ikms = analysis.data[key].k_ikms
# apply_hull=False: the initial point is outside the emulator training hull
# (rejected by the likelihood), but we only want to look at the model there
ini_model_P1D_kms = analysis.theory.get_p1d_kms(
    zs, k_ikms, like_params=initial_point, apply_hull=False
)[0]

# %%
# evaluate model for other values of input parameters, only changing As
zs = analysis.data[key].z
k_ikms = analysis.data[key].k_ikms

new_point = deepcopy(initial_point)
new_point["As"]["value"] *= 1.1

new_As_model_P1D_kms = analysis.theory.get_p1d_kms(
    zs, k_ikms, like_params=new_point, apply_hull=False
)[0]

# %% [markdown]
# Show ratio of both predictions

# %%
ii = 0
plt.plot(
    k_ikms[ii],
    new_As_model_P1D_kms[ii] / ini_model_P1D_kms[ii],
    label="z = " + str(zs[ii]),
)
plt.ylabel("$P_\mathrm{1D}(k)/P_\mathrm{1D}^\mathrm{ini}(k)$")
plt.xlabel("$k_\parallel$ [km/s]")
plt.legend()
plt.show()

# %% [markdown]
# ### Compressed parameters

# %%
blob = analysis.theory.get_blob_for_parameters(initial_point)
ini_Delta2_star = blob[0]
ini_n_star = blob[1]
print(ini_Delta2_star, ini_n_star)

# %%
blob = analysis.theory.get_blob_for_parameters(new_point)
new_Delta2_star = blob[0]
new_n_star = blob[1]
print(new_Delta2_star, new_n_star)

# %%
# as expected, 10% larger value of the new parameter
new_Delta2_star/ini_Delta2_star

# %% [markdown]
# ## Run minimizer

# %% [markdown]
# Get value of parameters close to best fit again

# %%
initial_point = analysis.fitter.initial_parameters()
analysis.fitter.get_chi2(initial_point)

# %% [markdown]
# Run minimizer starting from this point, it should stop the minimization soon

# %%
analysis.run_minimizer(initial_point)

# %% [markdown]
# Evaluate for the new best fit

# %%
best_fit_point = analysis.fitter.mle
analysis.like.plot_p1d(best_fit_point)

# %%
from cup1d.utils.blinding import apply_unblinding

# Hessian-based errors at the best fit. 'finite_difference' is the more
# robust (and slower) estimator; 'gauss_newton' is cheaper. Compare both.
errors = {}
method = "gauss_newton"
analysis.fitter.estimate_mle_errors(method=method)
errors[method] = {
    "params": dict(analysis.fitter.mle_errors),
    "cosmo": dict(analysis.fitter.mle_cosmo_errors),
    "cosmo_cov": analysis.fitter.mle_cosmo_covariance.copy(),
}
print(method, "rank of Hessian:", analysis.fitter.mle_hessian_rank,
        "of", analysis.fitter.ndim)

# %%
# Compressed cosmology: blinded value minus offsets, with the errors of each method
mle_cosmo_unblind = apply_unblinding(
    analysis.like.blind, analysis.fitter.mle_cosmo.copy()
)
for par in ("Delta2_star", "n_star", "alpha_star"):
    print(f"{par:12s} {mle_cosmo_unblind[par]: .5f}", *(
        f"+/- {errors[m]['cosmo'][par]:.5f} ({m})" for m in errors
    ))

# %%
# Correlation of (Delta2_star, n_star, alpha_star)
cov = errors["gauss_newton"]["cosmo_cov"]
print(np.round(cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov))), 3))

# %%
# Errors on all free parameters (inf = not constrained by the data)
for name, err in errors["gauss_newton"]["params"].items():
    print(f"{name:16s} {analysis.fitter.mle[name]['value']:10.4f} +/- {err:.4f}")

analysis.fitter.save_minimizer_results()

# %% [markdown]
# ## Read chain

# %%
path = "/home/jchaves/Proyectos/projects/lya/data/out_DESI_DR1/DESIY1_QMLE3/global_opt/CH24_mpgcen_gpr/chain_7/blobs.npy"
base_chain = np.load(path)

results = {}
results["Delta2_star"] = base_chain["Delta2_star"].reshape(-1)
results["n_star"] = base_chain["n_star"].reshape(-1)

for par in results:
    print(np.median(results[par]))

# %% [markdown]
# Apply unblinding

# %%
from cup1d.utils.blinding import apply_unblinding

results_unblind = apply_unblinding(analysis.like.blind, results)

# %%
for par in results_unblind:
    print(np.median(results_unblind[par]))

# %% [markdown]
# Compare the unblinded sampler samples with the unblinded MLE. The blinding
# offsets are additive, so they are removed from the MLE location but not from
# its covariance-derived errors.

# %%
analysis.fitter.estimate_mle_errors(method="gauss_newton")
mle_cosmo_unblind = apply_unblinding(
    analysis.like.blind, analysis.fitter.mle_cosmo.copy()
)
from cup1d.postprocessing.posterior import PosteriorSamples
from cup1d.postprocessing.posterior.star import overlay_gaussian, plot_star_posterior

samples = PosteriorSamples(
    np.column_stack([results_unblind["Delta2_star"], results_unblind["n_star"]]),
    ["Delta2_star", "n_star"],
)
fig = plot_star_posterior(samples)
# 1 sigma ellipse in the 1D convention (Delta chi2 = 1)
overlay_gaussian(
    fig,
    mle_cosmo_unblind,
    analysis.fitter.mle_cosmo_covariance[:2, :2],
    nsigma=1,
    label="Minimizer",
    posterior_label="Sampler contours",
)
plt.show()

# %% [markdown]
# ## Reload the saved minimizer result
#
# The YAML configuration rebuilds the likelihood, after which the saved fit
# state is restored. Loading does not create another output directory.

# %%
minimizer_results = os.path.join(
    analysis.fitter.save_directory, "minimizer_results.npy"
)
restored_analysis = Analysis.from_results(minimizer_results)
print(restored_analysis.fitter.mle_chi2)
print(restored_analysis.fitter.mle)
