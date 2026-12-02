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
# # Floor of the logarithmic metal and HCD amplitudes
#
# The amplitudes of the metal (`f_Lya_SiIII`, `f_Lya_SiII`, `f_SiIIa_SiIIb`) and
# HCD (`HCD_damp1-4`) contaminants are sampled in logarithm, with a lower prior
# bound (the floor) that is also their "off" value: with
# `cont_log_amp_min: F`, an amplitude at `F` is exactly zero
# (`fid_cont.log_amp_off`). By default the bound is -10 and "off" is far below
# (-20 / -21.5), so at the bound a component is small but not zero.
#
# Raising the floor removes the flat direction between the default floor and
# `F` (good for the chains) if it does not cost chi2. Starting from the
# baseline best fit, for each floor `F`:
#
# 1. the amplitudes below `F` are set to `F` (switched off) and the chi2 is
#    recomputed at the best fit;
# 2. optionally (`RUN_MINIMIZATION`), the fit is redone from there, so the
#    other parameters can compensate.
#
# Star parameters are printed as differences from the baseline best fit (the
# blinding offset cancels).

# %%
import os

os.environ.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) - 2)))

import tempfile
from pathlib import Path

import numpy as np

from cup1d import Analysis, Args

RESULT = Path(
    "~/Proyectos/projects/lya/data/out_DESI_DR1/DESIY1_QMLE3/global_opt/lace_mpg/chain_2/minimizer_results.npy"
).expanduser()
FLOORS = [-10.0, -9.0, -8.0, -7.0, -6.0, -5.0]
RUN_MINIMIZATION = False  # a few minutes per floor

# %% [markdown]
# ## Baseline best fit

# %%
base = Analysis.from_results(RESULT)
best = base.fitter.parameters_from_sampling_point(base.fitter.mle_cube)
chi2_base = base.like.get_chi2(best)
star_base = np.array([base.fitter.mle_cosmo[name] for name in ("Delta2_star", "n_star")])
print(f"baseline chi2 = {chi2_base:.3f} (saved {base.fitter.mle_chi2:.3f})")
amplitudes = [name for name in base.like.free_param_names
              if name.startswith(("f_Lya_SiIII", "f_Lya_SiII", "f_SiIIa_SiIIb", "HCD_damp"))
              and base.like.free_params[name]["min_value"] <= -9.0]
print("logarithmic amplitudes:")
for name in amplitudes:
    print(f"  {name:18s} {best[name]:8.3f}")

# %% [markdown]
# ## Raised floors

# %%
config = base.args.to_config()
rows = []
for floor in FLOORS:
    args = Args._from_overrides({**config, "cont_log_amp_min": floor}, verbose=False)
    analysis = Analysis(args, out_folder=tempfile.mkdtemp())
    like, fitter = analysis.like, analysis.fitter
    point = dict(best)
    switched_off = []
    for name in amplitudes:
        if point[name] < like.free_params[name]["min_value"]:
            point[name] = like.free_params[name]["min_value"]
            switched_off.append(name)
    chi2 = like.get_chi2(point)
    row = {"floor": floor, "off": switched_off, "dchi2": chi2 - chi2_base}
    if RUN_MINIMIZATION:
        fitter.run_minimizer(log_func_minimize=fitter.minus_log_prob,
                             p0=fitter.sampling_point_from_parameters(point), restart=True)
        star = np.array([fitter.mle_cosmo[name] for name in ("Delta2_star", "n_star")])
        row.update(dchi2_min=fitter.mle_chi2 - chi2_base, dstar=star - star_base,
                   near=fitter.near_prior_bounds(fraction=0.05, text=True))
    rows.append(row)

# %%
for row in rows:
    text = (f"floor {row['floor']:5.1f}: {len(row['off']):2d} amplitudes switched off, "
            f"chi2 - baseline at the best fit {row['dchi2']:+8.3f}")
    if "dchi2_min" in row:
        text += (f"; re-minimized {row['dchi2_min']:+8.3f}, "
                 f"dDelta2_star {row['dstar'][0]:+.4f}, dn_star {row['dstar'][1]:+.4f}")
    print(text)
    if row["off"]:
        print("    off:", ", ".join(row["off"]))
    if "near" in row:
        print("   ", row["near"].replace("\n", "\n    "))

# %%
