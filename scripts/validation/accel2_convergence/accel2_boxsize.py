# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.7
# ---

# %% [markdown]
# # ACCEL2 frontier grid: effect of box size on P1D
#
# Ratio of the P1D of simulations with the **same resolution** and different box
# (`l<box Mpc/h>_r<cell kpc/h>`): L160 / L320 and L320 / L640 at r100, L160 / L320 at r50.
# Each at its own (native) mean flux. A box misses the modes longer than itself (in all three
# directions; P1D at a given k integrates over k_perp), which changes the large-scale power
# and, through mode coupling, the small scales and the mean flux. LaCE (MP-Gadget) boxes are
# 67.5 Mpc (45.6 Mpc/h), smaller than any of these, so this is a trend to extrapolate, not a
# direct correction. The k bins of different boxes differ (spacing 2 pi / L): both P1D are
# averaged in common log bins first.
#
# Error bars: scatter of the per-axis ratio / sqrt(3) (the boxes have different phases, so
# cosmic variance dominates at low k).

# %%
import numpy as np
import matplotlib.pyplot as plt
from accel2_grid import load, ratio, K_DESI_MAX, K_HIRES_MAX

# %% [markdown]
# ## Normalization check
#
# The files call P1D "not normalized". If the normalization depended on the box, the
# ratios between boxes would be offset by a constant factor (e.g. 2 for L160 / L320) at all k.

# %%
for sim in ("l160_r100", "l320_r100", "l640_r100"):
    d = load(sim)[3.0]
    sel = (d["k"] > 1) & (d["k"] < 2)
    print(f"{sim}: mean P1D at 1 < k < 2/Mpc, z = 3: {d['p'][sel].mean():.4g}; k spacing {d['k'][1] - d['k'][0]:.4f}/Mpc")

# %%
edges = np.geomspace(0.03, 12, 40)
pairs = [("l160_r100", "l320_r100"), ("l320_r100", "l640_r100"), ("l160_r50", "l320_r50")]
ratios = {pair: ratio(*pair, edges) for pair in pairs}
zs = sorted(set().union(*[set(r) for r in ratios.values()]))
print("redshifts:", zs)

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
axes = axes.ravel()
colors = dict(zip(pairs, ("tab:blue", "tab:red", "tab:green")))
for ax, z in zip(axes, zs):
    for pair, r in ratios.items():
        if z in r:
            k, rr, e = r[z]
            ax.errorbar(k, rr, e, fmt=".-", ms=3, lw=0.8, color=colors[pair], label=f"{pair[0]} / {pair[1]}")
    ax.axvline(0.09, color="0.6", ls="--", lw=1)
    ax.axvline(K_DESI_MAX, color="0.6", ls=":", lw=1)
    ax.axvline(K_HIRES_MAX, color="0.6", ls=":", lw=1)
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_title(f"z = {z}", fontsize=10)
for ax in axes[len(zs):]:
    ax.axis("off")
axes[0].set_ylim(0.8, 1.2)
axes[0].legend(fontsize=7)
for ax in axes[-3:]:
    ax.set_xlabel("k [1/Mpc]  (dashed: DESI k_min; dotted: DESI, hires k_max)")
fig.suptitle("ACCEL2: P1D ratio at fixed resolution, different box size")
fig.tight_layout()
fig.savefig("accel2_boxsize.png", dpi=110)

# %% [markdown]
# ## Size at the data scales
#
# Ratio − 1 (percent) at k = 0.1, 0.3, 1, 3.5/Mpc (nearest log bin), and the mean over
# 0.5 < k < 5/Mpc (amplitude offset).

# %%
probe = [0.1, 0.3, 1.0, 3.5]
print(f"{'pair':22s} {'z':>4s}  " + "  ".join(f"k={k:<4}" for k in probe) + "   mean 0.5-5")
for pair, r in ratios.items():
    for z, (k, rr, e) in r.items():
        vals = [100 * (rr[np.argmin(np.abs(np.log(k / kp)))] - 1) for kp in probe]
        sel = (k > 0.5) & (k < 5)
        print(f"{pair[0] + '/' + pair[1]:22s} {z:4.1f}  " + "  ".join(f"{v:+6.2f}%" for v in vals)
              + f"   {100 * (np.nanmean(rr[sel]) - 1):+6.2f}%")

# %% [markdown]
# ## At a common mean flux
#
# As in the resolution notebook: fit the mean-flux shift on 0.1 < k < 0.5/Mpc with the
# mpg_central response and divide it out. The box changes the large scales too, so this
# removes any flat offset, whatever its origin; what is left is the k-dependence.

# %%
from accel2_grid import match_mean_flux

print(f"{'pair':22s} {'z':>4s} {'F_a/F_b-1':>9s}  " + "  ".join(f"k={k:<4}" for k in probe))
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
axes = axes.ravel()
for pair, r in ratios.items():
    for z, (k, rr, e) in r.items():
        x, rm = match_mean_flux(k, rr, z)
        vals = [100 * (rm[np.argmin(np.abs(np.log(k / kp)))] - 1) for kp in probe]
        print(f"{pair[0] + '/' + pair[1]:22s} {z:4.1f} {100 * (np.exp(x) - 1):+8.2f}%  " + "  ".join(f"{v:+6.2f}%" for v in vals))
        ax = axes[zs.index(z)]
        ax.errorbar(k, rm, e, fmt=".-", ms=3, lw=0.8, color=colors[pair], label=f"{pair[0]} / {pair[1]}")
for ax, z in zip(axes, zs):
    ax.axvline(K_DESI_MAX, color="0.6", ls=":", lw=1)
    ax.axvline(K_HIRES_MAX, color="0.6", ls=":", lw=1)
    ax.axvspan(0.1, 0.5, color="0.9", zorder=0)
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_title(f"z = {z}", fontsize=10)
axes[0].set_ylim(0.9, 1.1)
axes[0].legend(fontsize=7)
fig.suptitle("ACCEL2: P1D ratio at fixed resolution, different box, at a common mean flux")
fig.tight_layout()
fig.savefig("accel2_boxsize_matched.png", dpi=110)
