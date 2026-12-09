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
# # Is the GP predictive variance of `forest_mpg_gp` a good error estimate?
#
# cup1d adds an emulator covariance to the likelihood: the leave-one-out (l1O)
# P1D error of `forest_mpg_gp`, the same at every point of parameter space
# (`ForestFlow/data/covariance/l1O_cov_forest_mpg_gp.npy`). The GP also predicts
# its own error at each point. Before using it as a position-dependent emulator
# covariance (`docs/remaining_tests.md`), we check that it is calibrated:
#
# 1. **Arinyo parameters.** Each of the 31 l1O GPs (`l1O_<sim>.pkl`, trained
#    without one simulation) predicts the 8 transformed Arinyo parameters of the
#    snapshots of its held-out simulation. The error, divided by the GP's
#    predicted standard deviation, should follow N(0, 1). We also look at it
#    against the distance to the centre of the training set.
# 2. **P1D.** The GP standard deviation is propagated to P1D (one 1-sigma step
#    per Arinyo output, added in quadrature) for the 30 x 11 snapshots behind
#    cup1d's l1O covariance, and compared with the actual l1O P1D error.
#
# The GP has one shared kernel for the 8 outputs, so its predicted standard
# deviation is the same for all of them (in standardized transformed units) and
# it says nothing about correlations between outputs: the P1D propagation
# treats them as independent. The GP's nugget (`alpha` = 1e-4, a variance in
# standardized units) is not part of scikit-learn's predicted standard
# deviation; it is shown separately (`sigma_tot`).

# %%
import os
import time
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator.arinyo_gp import ArinyoGPEmulator, prepare_arinyo_gp_training_data
from forestflow.model.arinyo import ArinyoModel
from lace.cosmo import cosmology

FF = Path(forestflow.__file__).resolve().parents[1]
GP_DIR = FF / "data" / "gp_emulators"
FIT_KEY = "arinyo_fixp3d"
KMAX_MPC = 6.0  # as cup1d's l1O covariance (compute_cov.py)
OUT = Path(os.environ.get("SCRATCH", "/tmp")) / "gp_variance"
OUT.mkdir(parents=True, exist_ok=True)
P1D_CACHE = OUT / "p1d_gp_sigma.npz"  # delete to recompute (~2 min)

# %% [markdown]
# ## Training data and GPs
#
# The GPs were trained on the `Cabayol23_fixp3d` archive with `mpg_central`,
# z <= 4.6: 30 hypercube simulations x 55 snapshots (11 z x 5 mean-flux
# rescalings) plus 11 central snapshots.

# %%
archive = GadgetArchive3D(postproc="Cabayol23_fixp3d", addcentral=True)
records = [r for r in archive.training_data if r["z"] <= 4.6]
full_gp = ArinyoGPEmulator.load(GP_DIR / "forest_mpg_gp.pkl")
transform, inputs, outputs = full_gp.transform, full_gp.input_labels, full_gp.output_labels
data = prepare_arinyo_gp_training_data(records, transform, inputs, outputs, fit_key=FIT_KEY)
groups = np.asarray(data.group_ids)
sims = sorted(set(groups))
ALPHA = full_gp.gp.alpha
print(len(records), "snapshots,", len(sims), "simulations; alpha =", ALPHA)
print("full GP kernel:", full_gp.gp.kernel_)

# %% [markdown]
# ## 1. Arinyo parameters: l1O error over predicted standard deviation

# %%
mu_in, sd_in = data.inputs.mean(axis=0), data.inputs.std(axis=0)


def distance(x):
    """RMS distance to the centre of the training inputs, in units of their spread."""
    return np.sqrt(np.mean(((x - mu_in) / sd_in) ** 2, axis=-1))


res = {k: [] for k in ("sim", "resid", "sigma", "sigma_full", "dist", "z")}
z_all = np.asarray([r["z"] for r in records])
for sim in sims:
    gp = ArinyoGPEmulator.load(GP_DIR / f"l1O_{sim}.pkl")
    assert sim not in gp.metadata["groups"] and gp.gp.alpha == ALPHA
    sel = groups == sim
    x = data.inputs[sel]
    mean, std = gp.gp.predict(x, return_std=True)
    _, std_full = full_gp.gp.predict(x, return_std=True)
    res["sim"] += [sim] * sel.sum()
    res["resid"].append(mean - data.targets[sel])
    res["sigma"].append(std if std.ndim == 1 else std[:, 0])
    res["sigma_full"].append(std_full if std_full.ndim == 1 else std_full[:, 0])
    res["dist"].append(distance(x))
    res["z"].append(z_all[sel])
for k in res:
    res[k] = np.asarray(res[k]) if k == "sim" else np.concatenate(res[k])
sigma_tot = np.sqrt(res["sigma"] ** 2 + ALPHA)
zscore = res["resid"] / res["sigma"][:, None]
zscore_tot = res["resid"] / sigma_tot[:, None]

print(f"{'output':9s} {'rms resid':>9s} {'std z':>7s} {'std z_tot':>9s} {'|z|<1':>6s} {'|z|<2':>6s}")
for j, name in enumerate(outputs):
    zz = zscore[:, j]
    print(f"{name:9s} {np.sqrt(np.mean(res['resid'][:, j]**2)):9.4f} {zz.std():7.2f} "
          f"{zscore_tot[:, j].std():9.2f} {np.mean(np.abs(zz) < 1):6.2f} {np.mean(np.abs(zz) < 2):6.2f}")
print(f"predicted sigma: median {np.median(res['sigma']):.4f}, 5-95% "
      f"{np.percentile(res['sigma'], 5):.4f}-{np.percentile(res['sigma'], 95):.4f}; "
      f"nugget sqrt(alpha) = {np.sqrt(ALPHA):.4f}")
print("N(0,1): |z|<1 0.68, |z|<2 0.95")

# %%
fig, axes = plt.subplots(2, 4, figsize=(15, 6.5), sharex=True)
grid = np.linspace(-5, 5, 200)
for j, (ax, name) in enumerate(zip(axes.flat, outputs)):
    zz = np.clip(zscore[:, j], -5, 5)
    ax.hist(zz, bins=50, range=(-5, 5), density=True, color="C0", alpha=0.6,
            label=f"std {zscore[:, j].std():.2f}")
    ax.plot(grid, stats.norm.pdf(grid), "k", lw=1, label="N(0, 1)")
    ax.set_title(name)
    ax.legend(fontsize=7)
for ax in axes[-1]:
    ax.set_xlabel("l1O error / GP sigma (clipped at 5)")
fig.suptitle("Transformed Arinyo parameters, all 1661 held-out snapshots of the 31 l1O GPs")
fig.tight_layout()

# %% [markdown]
# ### Against the distance to the training centre
#
# Each point is one held-out simulation: the RMS over its snapshots and the 8
# outputs of the l1O error, and of the predicted sigma. A calibrated GP puts the
# points on the diagonal of the right panel.

# %%
per_sim = []
for sim in sims:
    s = res["sim"] == sim
    per_sim.append((np.mean(res["dist"][s]),
                    np.sqrt(np.mean(res["resid"][s] ** 2)),
                    np.sqrt(np.mean(res["sigma"][s] ** 2)),
                    np.sqrt(np.mean(res["sigma_full"][s] ** 2)),
                    zscore[s].std()))
per_sim = np.asarray(per_sim)
order = np.argsort(per_sim[:, 0])
print(f"{'sim':12s} {'distance':>8s} {'rms err':>8s} {'GP sigma':>8s} {'full-GP sigma':>13s} {'std z':>6s}")
for i in order:
    print(f"{sims[i]:12s} {per_sim[i, 0]:8.2f} {per_sim[i, 1]:8.4f} {per_sim[i, 2]:8.4f} "
          f"{per_sim[i, 3]:13.4f} {per_sim[i, 4]:6.2f}")
rho = stats.spearmanr(per_sim[:, 2], per_sim[:, 1])
print(f"Spearman rank correlation, GP sigma vs actual error over simulations: {rho.correlation:.2f} "
      f"(p = {rho.pvalue:.2g})")

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
ax = axes[0]
ax.scatter(res["dist"], res["sigma"], s=3, c=res["z"], cmap="viridis", label="l1O GP sigma")
ax.scatter(res["dist"], res["sigma_full"], s=3, c="0.6", label="full GP sigma (has seen it)")
ax.set_xlabel("distance to training centre"); ax.set_ylabel("predicted sigma (standardized)")
ax.legend(fontsize=7, markerscale=3)
ax = axes[1]
ax.scatter(per_sim[:, 0], per_sim[:, 1], label="actual rms error")
ax.scatter(per_sim[:, 0], per_sim[:, 2], marker="x", label="rms GP sigma")
ax.set_xlabel("distance to training centre"); ax.set_ylabel("per simulation"); ax.legend(fontsize=8)
ax = axes[2]
ax.scatter(per_sim[:, 2], per_sim[:, 1])
for i, sim in enumerate(sims):
    ax.annotate(sim.replace("mpg_", ""), per_sim[i, 2:0:-1], fontsize=6)
lim = [0, 1.05 * per_sim[:, 1:3].max()]
ax.plot(lim, lim, "k:", lw=1)
ax.set_xlabel("rms GP sigma"); ax.set_ylabel("actual rms l1O error")
ax.set_title(f"Spearman {rho.correlation:.2f}")
fig.tight_layout()

# %% [markdown]
# ## 2. P1D: GP sigma propagated, against the l1O error used by cup1d
#
# The 30 hypercube simulations without mean-flux rescaling, 11 redshifts,
# 0 < k < 6 /Mpc, exactly as `data_for_l10_forest` (`compute_cov.py`). For each
# snapshot: `r = P_emu / P_fit - 1` (l1O GP against the projection of the
# Arinyo fit), and the GP's P1D sigma
# `sigma_P = sqrt(sum_j (P(y + sigma e_j) / P(y) - 1)^2)` from a 1-sigma step of
# each transformed output `j`.

# %%
def p1d_gp_sigma():
    ref = [r for r in archive.training_data
           if r["sim_label"] == "mpg_2" and r.get("val_scaling", 1.0) == 1.0]
    zz = np.unique([r["z"] for r in ref])
    k_all = ref[0]["k_iMpc"]
    ksel = (k_all > 0) & (k_all < KMAX_MPC)
    k = k_all[ksel]
    shape = (len(archive.list_sim_cube), len(zz), len(k))
    rel, sig, sig_full = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    steps_out = np.zeros((len(outputs),) + shape)  # P1D step of each output
    mask = np.zeros(shape[:2], dtype=bool)
    t0 = time.time()
    for isim, sim in enumerate(archive.list_sim_cube):
        gp = ArinyoGPEmulator.load(GP_DIR / f"l1O_{sim}.pkl")
        snaps = [r for r in archive.training_data
                 if r["sim_label"] == sim and r.get("val_scaling", 1.0) == 1.0]
        model = ArinyoModel(cosmology.Cosmology(cosmo_params_dict=snaps[0]["cosmo_params"]))
        lin = model.linear.get_linear_theory(zz)
        for snap in snaps:
            iz = np.argmin(np.abs(zz - snap["z"]))
            if abs(zz[iz] - snap["z"]) > 0.01 or FIT_KEY not in snap:
                continue
            emu_in = {p: snap[p] for p in inputs}
            mean_t, std_t = gp.predict_transformed(emu_in, return_std=True)
            _, std_full = full_gp.predict_transformed(emu_in, return_std=True)
            s, s_full = float(std_t[outputs[0]]), float(std_full[outputs[0]])

            def p1d(transformed):
                phys = transform.transf_stand(dict(transformed), type_stand="output", direct=False)
                return np.squeeze(model.P1D_Mpc(lin, snap["z"], k, phys))

            p_emu = p1d(mean_t)
            p_fit = np.squeeze(model.P1D_Mpc(lin, snap["z"], k, snap[FIT_KEY]))
            steps = []
            for name in outputs:
                shifted = dict(mean_t)
                shifted[name] = mean_t[name] + s
                steps.append(p1d(shifted) / p_emu - 1)
            rel[isim, iz] = p_emu / p_fit - 1
            sig[isim, iz] = np.sqrt(np.sum(np.square(steps), axis=0))
            steps_out[:, isim, iz] = steps
            sig_full[isim, iz] = sig[isim, iz] * s_full / s  # linear in the step size
            mask[isim, iz] = True
        print(f"{sim}: {time.time() - t0:.0f} s", flush=True)
    return dict(z=zz, k_Mpc=k, rel=rel, sigma=sig, sigma_full=sig_full, mask=mask, steps=steps_out)


if P1D_CACHE.is_file() and "steps" in np.load(P1D_CACHE):
    p1 = dict(np.load(P1D_CACHE))
else:
    p1 = p1d_gp_sigma()
    np.savez(P1D_CACHE, **p1)
zz, k, rel, sig, sig_full, mask = (p1[n] for n in ("z", "k_Mpc", "rel", "sigma", "sigma_full", "mask"))
mask = mask.astype(bool)
print(mask.sum(), "snapshots of", mask.size)

steps = p1["steps"]

# Consistency with the file cup1d uses
stored = np.load(FF / "data" / "covariance" / "l1O_cov_forest_mpg_gp.npy", allow_pickle=True).item()
both = mask & stored["mask"]
print("max |r - stored rel_diff| =", np.max(np.abs(rel[both] - stored["rel_diff"][both])))

# %%
nug = np.sqrt(1 + ALPHA / np.median(res["sigma"]) ** 2)  # rough size of the nugget term
zs = rel / np.where(sig > 0, sig, np.nan)
l1o_std = np.sqrt(np.diag(stored["cov_zk"])).reshape(len(zz), len(k))
print(f"P1D: std of r / sigma_GP over all (sim, z, k) = {np.nanstd(zs[mask]):.2f} "
      f"(nugget would change sigma by a factor ~{nug:.3f})")
for lo, hi in ((0, 1), (1, 3), (3, 6)):
    kk = (k >= lo) & (k < hi)
    print(f"  {lo}-{hi} /Mpc: std(r / sigma_GP) {np.nanstd(zs[mask][:, kk]):.2f};  median sigma_GP "
          f"{np.median(sig[mask][:, kk]):.4f}, l1O std (cup1d) {np.median(l1o_std[:, kk]):.4f}, "
          f"median full-GP sigma {np.median(sig_full[mask][:, kk]):.4f}")

# %%
fig, axes = plt.subplots(3, 4, figsize=(15, 9.5), sharex=True, sharey=True)
for iz, ax in enumerate(axes.flat):
    if iz >= len(zz):
        ax.set_visible(False)
        continue
    m = mask[:, iz]
    ax.plot(k, l1o_std[iz], "k", lw=1.6, label="l1O std over sims (cup1d)")
    ax.plot(k, np.sqrt(np.mean(rel[m, iz] ** 2, axis=0)), "k:", lw=1, label="l1O rms")
    ax.plot(k, np.median(sig[m, iz], axis=0), "C0", label="GP sigma, median")
    ax.fill_between(k, *np.percentile(sig[m, iz], [16, 84], axis=0), color="C0", alpha=0.2)
    ax.plot(k, np.median(sig_full[m, iz], axis=0), "C1", lw=1, label="full-GP sigma, median")
    ax.set_title(f"z = {zz[iz]:.2f}")
    ax.set_xscale("log"); ax.set_yscale("log")
for ax in axes[-1]:
    ax.set_xlabel(r"$k_\parallel$ [1/Mpc]")
for ax in axes[:, 0]:
    ax.set_ylabel("relative P1D error")
axes[0, 0].legend(fontsize=7)
fig.suptitle("P1D: GP-predicted error of the l1O GPs vs their actual l1O error")
fig.tight_layout()

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
ax = axes[0]
for lo, hi, c in ((0, 1, "C0"), (1, 3, "C1"), (3, 6, "C2")):
    kk = (k >= lo) & (k < hi)
    v = np.clip(zs[mask][:, kk].ravel(), -6, 6)
    ax.hist(v, bins=60, range=(-6, 6), density=True, histtype="step", color=c,
            label=f"{lo}-{hi} /Mpc: std {np.nanstd(zs[mask][:, kk]):.2f}")
ax.plot(np.linspace(-6, 6, 200), stats.norm.pdf(np.linspace(-6, 6, 200)), "k", lw=1, label="N(0, 1)")
ax.set_xlabel("r / sigma_GP (clipped at 6)"); ax.legend(fontsize=7)
ax = axes[1]
ax.plot(k, np.nanstd(np.where(mask[..., None], zs, np.nan), axis=(0, 1)))
ax.axhline(1, color="k", ls=":")
ax.set_xscale("log"); ax.set_xlabel(r"$k_\parallel$ [1/Mpc]"); ax.set_ylabel("std of r / sigma_GP")
ax = axes[2]
rms_sim = np.sqrt(np.nanmean(np.where(mask[..., None], rel ** 2, np.nan), axis=(1, 2)))
sig_sim = np.sqrt(np.nanmean(np.where(mask[..., None], sig ** 2, np.nan), axis=(1, 2)))
ax.scatter(sig_sim, rms_sim)
for i, sim in enumerate(archive.list_sim_cube):
    ax.annotate(sim.replace("mpg_", ""), (sig_sim[i], rms_sim[i]), fontsize=6)
lim = [0, 1.05 * max(rms_sim.max(), sig_sim.max())]
ax.plot(lim, lim, "k:", lw=1)
rho_p = stats.spearmanr(sig_sim, rms_sim)
ax.set_xlabel("rms GP sigma (P1D)"); ax.set_ylabel("rms l1O P1D error")
ax.set_title(f"per simulation; Spearman {rho_p.correlation:.2f}")
fig.tight_layout()
print(f"P1D per simulation: Spearman {rho_p.correlation:.2f} (p = {rho_p.pvalue:.2g})")

# %% [markdown]
# ## 3. Why the P1D sigma is too large: one sigma for all outputs
#
# Contribution of each Arinyo output to the propagated P1D sigma, and the P1D
# sigma after rescaling each output's GP sigma by the std of its z-score in
# section 1 (a per-output calibration measured on the same l1O set, so this is
# an in-sample check, not a validated model).

# %%
calib = zscore.std(axis=0)
print("per-output calibration factors (std of z):", dict(zip(outputs, np.round(calib, 2))))
share = np.sqrt(np.mean(np.where(mask[None, ..., None], steps ** 2, np.nan), axis=(1, 2, 3)))
print("rms P1D step of a 1-sigma change, by output:",
      ", ".join(f"{n} {v:.4f}" for n, v in zip(outputs, share)))
sig_cal = np.sqrt(np.sum((calib[:, None, None, None] * steps) ** 2, axis=0))
zs_cal = rel / np.where(sig_cal > 0, sig_cal, np.nan)
for lo, hi in ((0, 1), (1, 3), (3, 6)):
    kk = (k >= lo) & (k < hi)
    print(f"  {lo}-{hi} /Mpc: median calibrated sigma {np.median(sig_cal[mask][:, kk]):.4f} "
          f"(l1O std {np.median(l1o_std[:, kk]):.4f}); std(r / calibrated sigma) "
          f"{np.nanstd(zs_cal[mask][:, kk]):.2f}")
rms_cal = np.sqrt(np.nanmean(np.where(mask[..., None], sig_cal ** 2, np.nan), axis=(1, 2)))
rho_c = stats.spearmanr(rms_cal, rms_sim)
print(f"per simulation, calibrated: Spearman {rho_c.correlation:.2f} (p = {rho_c.pvalue:.2g})")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
ax = axes[0]
for j, name in enumerate(outputs):
    ax.plot(k, np.sqrt(np.mean(steps[j][mask] ** 2, axis=0)), label=name)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel(r"$k_\parallel$ [1/Mpc]"); ax.set_ylabel("rms P1D change for a 1-sigma step")
ax.legend(fontsize=7, ncol=2)
ax = axes[1]
ax.plot(k, np.median(l1o_std, axis=0), "k", lw=1.6, label="l1O std (cup1d), median over z")
ax.plot(k, np.median(sig[mask], axis=0), "C0", label="GP sigma")
ax.plot(k, np.median(sig_cal[mask], axis=0), "C3", label="GP sigma, per-output calibrated")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"$k_\parallel$ [1/Mpc]")
ax.legend(fontsize=7)
fig.tight_layout()
