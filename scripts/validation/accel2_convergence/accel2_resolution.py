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
# # ACCEL2 frontier grid: effect of resolution on P1D
#
# Ratio of the P1D of simulations with the **same box** and different resolution
# (`l<box Mpc/h>_r<cell kpc/h>`): r50 / r25 and r100 / r25 in the 160 Mpc/h box, r100 / r50
# in the 320 Mpc/h box. Each simulation at its own (native) mean flux and thermal state, as
# a simulation suite gives them. Question: how much does limited resolution change P1D on
# the scales of DESI DR1 (k < 3.55/Mpc) and hires (k < 5.43/Mpc), as a first idea of the
# error from the resolution of the LaCE (MP-Gadget) training simulations. MP-Gadget is an
# SPH code, ACCEL2 a grid code, so the resolution scales are not equivalent; LaCE boxes
# are 67.5 Mpc with 768^3 particles (88 kpc mean interparticle spacing, 59 kpc/h).
#
# Error bars: scatter of the per-axis ratio / sqrt(3).

# %%
import numpy as np
import matplotlib.pyplot as plt
from accel2_grid import ratio, K_DESI_MAX, K_HIRES_MAX

edges = np.geomspace(0.08, 12, 36)
pairs = [("l160_r50", "l160_r25"), ("l160_r100", "l160_r25"), ("l320_r100", "l320_r50")]
ratios = {pair: ratio(*pair, edges) for pair in pairs}
zs = sorted(set().union(*[set(r) for r in ratios.values()]))
print("redshifts:", zs)

# %%
fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
axes = axes.ravel()
colors = dict(zip(pairs, ("tab:blue", "tab:red", "tab:green")))
for ax, z in zip(axes, zs):
    for pair, r in ratios.items():
        if z in r:
            k, rr, e = r[z]
            ax.errorbar(k, rr, e, fmt=".-", ms=3, lw=0.8, color=colors[pair], label=f"{pair[0]} / {pair[1]}")
    for kmax, name in ((K_DESI_MAX, "DESI"), (K_HIRES_MAX, "hires")):
        ax.axvline(kmax, color="0.6", ls=":", lw=1)
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_title(f"z = {z}", fontsize=10)
for ax in axes[len(zs):]:
    ax.axis("off")
axes[0].set_ylim(0.8, 1.2)
axes[0].legend(fontsize=7)
for ax in axes[-3:]:
    ax.set_xlabel("k [1/Mpc]  (dotted: DESI and hires k_max)")
fig.suptitle("ACCEL2: P1D ratio at fixed box, different resolution")
fig.tight_layout()
fig.savefig("accel2_resolution.png", dpi=110)

# %% [markdown]
# ## Size at the data scales
#
# Ratio − 1 (percent) at k = 1, 2, 3.5 and 5.4/Mpc (nearest log bin).

# %%
probe = [1.0, 2.0, 3.5, 5.4]
print(f"{'pair':22s} {'z':>4s}  " + "  ".join(f"k={k:<4}" for k in probe))
for pair, r in ratios.items():
    for z, (k, rr, e) in r.items():
        vals = [100 * (rr[np.argmin(np.abs(np.log(k / kp)))] - 1) for kp in probe]
        print(f"{pair[0] + '/' + pair[1]:22s} {z:4.1f}  " + "  ".join(f"{v:+6.2f}%" for v in vals))

# %% [markdown]
# ## Convergence and a correction to infinite resolution
#
# In the 160 Mpc/h box, with three resolutions (cell h = 25, 50, 100 kpc/h), assume
# P(h) = P_inf (1 + c h^q) at each k: the two ratios give q and the ratio of the best
# simulation to the converged one, r25 / inf = 1 + c 25^q (Richardson extrapolation).
# Unstable where the ratios are within their noise of 1.

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
print(" z    q (k = 1, 2, 3.5, 5.4/Mpc)        r25 / converged - 1 [%]")
for z in ratios[pairs[0]]:
    if z not in ratios[pairs[1]]:
        continue
    k, r50, _ = ratios[pairs[0]][z]
    _, r100, _ = ratios[pairs[1]][z]
    a, b = r50 - 1, r100 - 1  # c (50^q - 25^q) / (1 + c 25^q) ~ c 25^q (2^q - 1), c 25^q (4^q - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        q = np.log2(np.clip(b / a - 1, 1e-6, None))
        eps25 = a / (2 ** q - 1)
    good = (k > 0.3) & (k < 8)
    axes[0].semilogx(k[good], q[good], ".-", label=f"z = {z}")
    axes[1].semilogx(k[good], 100 * eps25[good], ".-", label=f"z = {z}")
    sel = [np.argmin(np.abs(np.log(k / kp))) for kp in probe]
    print(f"{z:.1f}  " + " ".join(f"{q[i]:5.2f}" for i in sel) + "     " + " ".join(f"{100 * eps25[i]:+6.2f}" for i in sel))
axes[0].set_ylabel("convergence order q")
axes[1].set_ylabel("r25 / converged - 1 [%]")
for ax in axes:
    ax.set_xlabel("k [1/Mpc]")
    ax.axvline(K_DESI_MAX, color="0.6", ls=":")
    ax.axvline(K_HIRES_MAX, color="0.6", ls=":")
    ax.legend(fontsize=7)
axes[0].set_ylim(0, 4)
fig.tight_layout()
fig.savefig("accel2_resolution_convergence.png", dpi=110)
