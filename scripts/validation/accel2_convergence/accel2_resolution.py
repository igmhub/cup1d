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

# %% [markdown]
# ## At a common mean flux
#
# The runs have different mean flux, which offsets the ratio at all k. The response of P1D to
# the mean flux (`mean_flux_response.py`: mpg_central tau rescalings; ForestFlow agrees) is
# nearly flat in k, d ln P1D / d ln F̄ ≈ −8.5 (z = 2) to −1 (z = 4.5). For each pair and z we
# fit the shift x = ln(F̄_coarse / F̄_fine) that explains the ratio on 0.1 < k < 0.5/Mpc and
# divide it out: the remaining ratio is the resolution effect at the mean flux of the finer
# run. Large-scale effects of resolution are absorbed into x. z = 5 uses the z = 4.5 response.
# The ACCEL2 runs all use single-fluid IC; we assume the IC effect is independent of resolution,
# so it cancels in these ratios.

# %%
from accel2_grid import match_mean_flux

fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
axes = axes.ravel()
matched = {}
print(f"{'pair':22s} {'z':>4s} {'F_a/F_b-1':>9s}  " + "  ".join(f"k={k:<4}" for k in probe))
for pair, r in ratios.items():
    for z, (k, rr, e) in r.items():
        x, rm = match_mean_flux(k, rr, z)
        matched[(pair, z)] = (k, rm, e, x)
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
axes[0].set_ylim(0.5, 1.1)
axes[0].legend(fontsize=7)
for ax in axes[-3:]:
    ax.set_xlabel("k [1/Mpc]  (grey: mean-flux matching range)")
fig.suptitle("ACCEL2: P1D ratio at fixed box, different resolution, at a common mean flux")
fig.tight_layout()
fig.savefig("accel2_resolution_matched.png", dpi=110)

# %% [markdown]
# ## Resolution of the LaCE and Nyx simulations
#
# By L / N (box over particles per side or grid cells per side): LaCE (MP-Gadget) 67.5 Mpc
# with 768³ particles: 88 kpc = 59 kpc/h, between ACCEL2 r50 and r100. Nyx emulator boxes
# 120 Mpc on a 4096³ grid: 29 kpc = 20 kpc/h, finer than the best ACCEL2 run (l160_r25 has
# 6144 cells: 26 kpc/h). SPH resolves dense gas better than its mean spacing and voids worse,
# so the MPG mapping is only indicative.

# %% [markdown]
# ## A parametric resolution correction
#
# Based on the pair closest to the MPG → Nyx range, l160_r50 / l160_r25 (cells 52 → 26 kpc/h;
# MPG 59, Nyx 20 kpc/h by L / N). It has no z = 3.6 snapshot (l160_r50 and l160_r100 only have
# z = 2.0, 2.6, 3.0, 4.0, 5.0). Fitted to the native ratio on 0.1 < k < 6/Mpc (emulator range):
#
#   ln r = a(k, z) x_z + b(k, z) x_z² − S(k, z) + T(k),
#   S = L / [1 + exp(−B (ln k − ln k_t))] + C k²   (logistic in ln k: zero on large scales),
#
# - x_z: mean-flux shift per z, through the mpg_central response (a, b: slope and curvature);
# - ln L, ln k_t, ln B, ln C quadratic in ln(1 + z);
# - T(k): one large-scale template for k < 0.5/Mpc shared by all z, with zero mean (both runs
#   have the same phases, so their few large-scale modes give the same residual at every z).
#
# Earlier attempts: pre-matching the mean flux on 0.1-0.5/Mpc biased the low k; a power law
# A k^α leaves 1-3% waves (z = 2) because it does not vanish on large scales and competes with
# the mean-flux shift; linear z-dependence leaves a 2.4% tilt at z = 4.
#
# To move a P1D from cell h_a to h_b we assume a smoothing λ ∝ cell: correction exp[s S(k, z)]
# with s = (h_a^α − h_b^α) / (52^α − 26^α), α = 1 (the slope of S at k ~ 2/Mpc, z = 3, is ~0.9).
# MPG → Nyx (59 → 20): s = 1.50; MPG → ACCEL2 (59 → 26): s = 1.27. SPH resolves the gas
# differently from a grid, so s for MPG is the uncertain part.

# %%
from scipy.optimize import least_squares
from mean_flux_response import load as load_response

blue = ("l160_r50", "l160_r25")
resp = load_response()


def response_coef(k, z, name):
    zc = float(np.clip(z, resp["z_mpg"][0], resp["z_mpg"][-1]))
    col = [np.interp(zc, resp["z_mpg"], resp[name][:, i]) for i in range(len(resp["k"]))]
    return np.interp(np.log(k), np.log(resp["k"]), col)


rows = []
for z, (k, r, e) in ratio(*blue, np.geomspace(0.08, 12, 40)).items():
    sel = (k > 0.1) & (k < 6) & np.isfinite(r)
    k = k[sel]
    rows.append((z, k, np.log(r[sel]), np.maximum(e[sel] / r[sel], 0.003),
                 response_coef(k, z, "a_mpg"), response_coef(k, z, "b_mpg")))
nz, nt = len(rows), int(np.sum(rows[0][1] < 0.5))


def shape_params(p, z):
    y = np.log((1 + z) / 4)
    return [p[3 * j] + p[3 * j + 1] * y + p[3 * j + 2] * y ** 2 for j in range(4)]


def S(p, z, k):
    lnL, lnkt, lnB, lnC = shape_params(p, z)
    return np.exp(lnL) / (1 + np.exp(-np.exp(lnB) * (np.log(k) - lnkt))) + np.exp(lnC) * k ** 2


def template(tm, k):
    out = np.zeros_like(k)
    out[k < 0.5] = (tm - tm.mean())[: np.sum(k < 0.5)]
    return out


def residuals(t):
    p, xs, tm = t[:12], t[12:12 + nz], t[12 + nz:]
    return np.concatenate([(lr - a * xs[i] - b * xs[i] ** 2 + S(p, z, k) - template(tm, k)) / er
                           for i, (z, k, lr, er, a, b) in enumerate(rows)])


starts = ([np.log(0.15), 0.5, 0, 0.5, 0.0, 0, 0.3, 0.0, 0, np.log(0.002), 1.0, 0],
          [np.log(0.3), 1.0, 0, 1.0, 0.0, 0, 0.0, 0.0, 0, np.log(0.003), 1.0, 0],
          [np.log(0.1), 0.5, 0, 0.0, 0.0, 0, 0.5, 0.0, 0, np.log(0.001), 2.0, 0])
fit = min((least_squares(residuals, list(s0) + [0.0] * (nz + nt), max_nfev=200000) for s0 in starts), key=lambda f: f.cost)
theta, xs, tm = fit.x[:12], fit.x[12:12 + nz], fit.x[12 + nz:]
for i, (z, k, lr, er, a, b) in enumerate(rows):
    d = lr - a * xs[i] - b * xs[i] ** 2 + S(theta, z, k) - template(tm, k)
    lnL, lnkt, lnB, lnC = shape_params(theta, z)
    print(f"z={z}: F(r50)/F(r25) - 1 = {100 * (np.exp(xs[i]) - 1):+.2f}%, rms(k>0.3) {100 * np.std(d[k > 0.3]):.2f}%, "
          f"max(k>0.3) {100 * np.max(np.abs(d[k > 0.3])):.2f}%; L {np.exp(lnL):.3g}, k_t {np.exp(lnkt):.3g}/Mpc, B {np.exp(lnB):.2f}, C {np.exp(lnC):.4f}")


def s_factor(h_from, h_to, a=1.0):
    return (h_from ** a - h_to ** a) / (52 ** a - 26 ** a)


def resolution_correction(k, z, h_from=59, h_to=20):
    """P1D(cell h_to) / P1D(cell h_from) at a common mean flux; k in 1/Mpc, cells in kpc/h."""
    return np.exp(s_factor(h_from, h_to) * S(theta, z, k))


fig, axes = plt.subplots(2, 2, figsize=(14, 8), gridspec_kw=dict(height_ratios=[3, 1.3]))
kk = np.geomspace(0.1, 6, 200)
for i, (z, k, lr, er, a, b) in enumerate(rows):
    y = np.exp(lr - a * xs[i] - b * xs[i] ** 2 - template(tm, k))
    (l,) = axes[0, 0].plot(k, y, ".", ms=4, label=f"z = {z}")
    axes[0, 0].plot(kk, np.exp(-S(theta, z, kk)), color=l.get_color(), lw=1)
    axes[1, 0].plot(k, 100 * (y / np.exp(-S(theta, z, k)) - 1), ".-", ms=3, lw=0.7, color=l.get_color())
for z in (2.2, 2.6, 3.0, 3.4, 3.8, 4.2):
    (l,) = axes[0, 1].plot(kk, resolution_correction(kk, z, 59, 20), label=f"z = {z}")
    axes[0, 1].plot(kk, resolution_correction(kk, z, 59, 26), color=l.get_color(), ls="--", lw=0.8)
zz = np.linspace(2.0, 5.0, 61)
for kp in (0.5, 1, 2, 3.5, 5.4):
    axes[1, 1].plot(zz, [100 * (resolution_correction(kp, z_, 59, 20) - 1) for z_ in zz], label=f"k = {kp}/Mpc")
axes[1, 1].set_xscale("linear")
axes[1, 1].set_xlabel("z  (MPG → Nyx correction vs z: checks the interpolation)")
axes[1, 1].set_ylabel("%")
axes[1, 1].legend(fontsize=6, ncol=2)
axes[0, 0].set_title("l160_r50 / l160_r25: mean flux and large-scale template removed (points), logistic + k² (lines)", fontsize=9)
axes[0, 0].set_ylim(0.45, 1.05)
axes[1, 0].set_ylabel("data / model − 1 [%]")
axes[1, 0].set_ylim(-2, 2)
axes[0, 1].set_title(f"MPG correction: to Nyx (solid, s = {s_factor(59, 20):.2f}), to ACCEL2 (dashed, s = {s_factor(59, 26):.2f})", fontsize=9)
axes[0, 1].set_ylim(0.95, 2.0)
for ax in (axes[0, 0], axes[1, 0], axes[0, 1]):
    ax.set_xscale("log")
    ax.axvline(K_DESI_MAX, color="0.6", ls=":")
    ax.axvline(K_HIRES_MAX, color="0.6", ls=":")
    ax.axhline(0 if ax is axes[1, 0] else 1, color="0.5", lw=0.5)
axes[1, 0].set_xlabel("k [1/Mpc]")
axes[0, 0].legend(fontsize=7)
axes[0, 1].legend(fontsize=7)
fig.tight_layout()
fig.savefig("accel2_resolution_model.png", dpi=110)

# %% [markdown]
# ## Case B: the runs share the mean flux
#
# The ACCEL2 paper (arXiv:2407.04473, Eq. 5) rescales every output to
# F̄ = exp[−0.0025 (1 + z)^3.7]. If the P1D files come from those rescaled skewers, the
# large-scale offset between resolutions is not a mean-flux difference but a real resolution
# effect (the paper finds ≥ 15% differences on large scales in P3D and a Lyα bias 15-30% higher
# at high z for the finer run). Then the correction keeps that offset: the mean-flux term
# a x_z + b x_z² is replaced by an amplitude D(z) (quadratic in ln(1 + z)), part of the
# correction:
#
#   ln r = −D(z) − S(k, z) + T(k),  correction exp[D(z) + S(k, z)].

# %%
def residuals_b(t):
    p, d, tm = t[:12], t[12:15], t[15:]
    out = []
    for z, k, lr, er, a, b in rows:
        y = np.log((1 + z) / 4)
        out.append((lr + (d[0] + d[1] * y + d[2] * y ** 2) + S(p, z, k) - template(tm, k)) / er)
    return np.concatenate(out)


fit_b = min((least_squares(residuals_b, list(theta) + [0.0, 0.0, 0.0] + list(tm), max_nfev=200000),
             least_squares(residuals_b, list(s0) + [0.0, 0.0, 0.0] + [0.0] * nt, max_nfev=200000))
            for s0 in starts[:1])
fit_b = min([fit_b[0], fit_b[1]], key=lambda f: f.cost)
theta_b, d_b, tm_b = fit_b.x[:12], fit_b.x[12:15], fit_b.x[15:]


def D_b(z):
    y = np.log((1 + z) / 4)
    return d_b[0] + d_b[1] * y + d_b[2] * y ** 2


for z, k, lr, er, a, b in rows:
    d = lr + D_b(z) + S(theta_b, z, k) - template(tm_b, k)
    print(f"case B z={z}: D = {D_b(z):+.4f} (large-scale P(r25)/P(r50) - 1 = {100 * (np.exp(D_b(z)) - 1):+.1f}%), "
          f"rms(k>0.3) {100 * np.std(d[k > 0.3]):.2f}%, max(k>0.3) {100 * np.max(np.abs(d[k > 0.3])):.2f}%")
print("THETA_B", np.round(theta_b, 6).tolist(), "D_B", np.round(d_b, 6).tolist())

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for z, k, lr, er, a, b in rows:
    (l,) = axes[0].plot(k, np.exp(lr - template(tm_b, k)), ".", ms=4, label=f"z = {z}")
    axes[0].plot(kk, np.exp(-D_b(z) - S(theta_b, z, kk)), color=l.get_color(), lw=1)
for z in (2.2, 2.6, 3.0, 3.4, 3.8, 4.2):
    (l,) = axes[1].plot(kk, np.exp(D_b(z) + S(theta_b, z, kk)), label=f"B, z = {z}")
    axes[1].plot(kk, np.exp(S(theta, z, kk)), color=l.get_color(), ls="--", lw=0.8)
axes[0].set_title("case B: native ratio (template removed) and model with amplitude D(z)", fontsize=9)
axes[1].set_title("correction P(26)/P(52): case B (solid), case A (dashed, mean flux matched)", fontsize=9)
for ax in axes:
    ax.set_xscale("log")
    ax.axvline(K_DESI_MAX, color="0.6", ls=":")
    ax.axvline(K_HIRES_MAX, color="0.6", ls=":")
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xlabel("k [1/Mpc]")
    ax.legend(fontsize=7)
fig.tight_layout()
fig.savefig("accel2_resolution_caseB.png", dpi=110)
