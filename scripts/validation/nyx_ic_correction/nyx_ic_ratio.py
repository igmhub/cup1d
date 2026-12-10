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
# # Nyx single-fluid initial conditions: P1D(nyx_3) / P1D(nyx_3_ic)
#
# `nyx_3` was run with single-fluid 2LPT initial conditions (baryons and dark matter
# with the same transfer function), `nyx_3_ic` (`bar_ic_grid_3`) with two-fluid
# initial conditions; everything else is the same. All Nyx simulations and ACCEL2
# have single-fluid initial conditions, MP-Gadget (the ForestFlow training set) does
# not. We measure the ratio, compare it with the Nyx team's `ref_nyx_ic_correction`
# C(k, z) (cup1d `models/contaminants/model_contaminants.py`) and fit a sigmoid in
# ln k to it, in two versions:
#
# * **raw**: each run at its own mean flux (default optical-depth rescaling); the
#   mean flux changes with the initial conditions, so dividing a Nyx mock by it gives
#   a two-fluid box with a lower mean flux than the recorded one;
# * **matched mF**: rescaling #1 of both runs, at the same mean flux (to 0.02%)
#   with each run's own thermal state (T0 within 1%, gamma within 0.1%); the
#   archive's rescalings are thermal post-processings with tau rescaled to a target
#   mean flux (`val_scaling` is the tau factor).
#
# Result: at the same mean flux, single-fluid / two-fluid = 1/C (the Nyx team's C is
# two-fluid / single-fluid at fixed IGM); the native ratio (own mean flux) is below 1
# and only resembles C in size.

# %%
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from lace.archive.nyx_archive import NyxArchive
from cup1d.models.contaminants.model_contaminants import ref_nyx_ic_correction

archive = NyxArchive()
Z_BAD = [3.6]  # nyx_3 z = 3.6 is broken in the archive (cup1d docs/problems.md #13)
K_MIN, K_MAX = 0.0, 0.08  # s/km (all box modes up to the hires range)

# %%
def entries(sim, ind_rescaling=0):
    """Axis-averaged entries and per-axis entries of one rescaling, keyed by z."""
    out = {}
    for e in archive.data:
        if e["sim_label"] == sim and e["ind_rescaling"] == ind_rescaling and 2.0 <= e["z"] <= 4.65:
            out.setdefault(round(float(e["z"]), 2), []).append(e)
    return out


def axis_mean(rows):
    return np.mean([r["P1D_Mpc"] for r in rows], axis=0), np.asarray([r["P1D_Mpc"] for r in rows])


single = entries("nyx_3")
two_all = {}
for e in archive.data:
    if e["sim_label"] == "nyx_3_ic" and 2.0 <= e["z"] <= 4.65:
        two_all.setdefault(round(float(e["z"]), 2), {}).setdefault(e["ind_rescaling"], []).append(e)
zs = [z for z in sorted(set(single) & set(two_all)) if z not in Z_BAD]
print("redshifts:", zs)

# %% [markdown]
# ## Ratios
#
# The two runs share phases only approximately (the ratio scatters by +-5% at
# k < 0.005 s/km), so the per-axis scatter of the ratio, divided by sqrt(3), is the
# error used in the fits.

# %%
ratios = {}
for z in zs:
    s_rows = single[z]
    k = np.asarray(s_rows[0]["k_iMpc"])
    k_kms = k / s_rows[0]["dkms_diMpc"]
    good = (k_kms > K_MIN) & (k_kms < K_MAX)
    good[np.flatnonzero(good)[0]] = False  # box fundamental mode: off the trend, ignored
    ps, ps_ax = axis_mean(s_rows)
    mf_s = float(np.mean([r["mF"] for r in s_rows]))
    # raw: default rescaling of nyx_3_ic
    pt, pt_ax = axis_mean(two_all[z][0])
    mf_t = float(np.mean([r["mF"] for r in two_all[z][0]]))
    raw = ps / pt
    raw_err = np.std(ps_ax / pt_ax, axis=0) / np.sqrt(3)
    # matched mF: rescaling #1 of both runs has the same mean flux (to 0.02%) and each
    # run's own thermal state (T0 within 1%, gamma within 0.1%)
    p1s, p1s_ax = axis_mean(entries("nyx_3", 1)[z])
    p1t, p1t_ax = axis_mean(two_all[z][1])
    matched = p1s / p1t
    matched_err = np.std(p1s_ax / p1t_ax, axis=0) / np.sqrt(3)
    mfs = np.array([np.mean([r["mF"] for r in entries("nyx_3", 1)[z]]), np.mean([r["mF"] for r in two_all[z][1]])])
    lo = 0
    ratios[z] = dict(k=k_kms[good], raw=raw[good], raw_err=raw_err[good],
                     matched=None if matched is None else matched[good],
                     matched_err=None if matched is None else matched_err[good],
                     mF_single=mf_s, mF_two=mf_t,
                     mF_matched=tuple(mfs))
    print(f"z={z}: mF single {mf_s:.4f}, two-fluid {mf_t:.4f} ({100 * (mf_s / mf_t - 1):+.2f}%), "
          f"rescaling #1 mF {ratios[z]['mF_matched'][0]:.4f} / {ratios[z]['mF_matched'][1]:.4f}")

# %% [markdown]
# ## Fits of the raw ratio
#
# The two runs share phases. The box fundamental mode is off the trend and dropped.
# Every point gets the same error (SIGMA = 1%), so that no point dominates the fit (the
# per-axis scatter over sqrt(3) is a poor error from 3 axes). Models, with x = ln k
# (k in s/km) and y = z - 3:
#
# * logistic: r = L + (U - L) / (1 + exp(-B (x - ln k_t))), first per z, then
#   globally with U, L, ln k_t, B polynomials in y of chosen orders;
# * polynomial: r = sum_ij c_ij x^i y^j.
#
# Compared by chi2 and BIC = chi2 + n_par ln n_data.

# %%
use = zs
K = np.concatenate([ratios[z]["k"] for z in use])
Y = np.concatenate([np.full(len(ratios[z]["k"]), z - 3.0) for z in use])
R = np.concatenate([ratios[z]["raw"] for z in use])
SIGMA = 0.01
E = np.full_like(R, SIGMA)
X = np.log(K)


def logistic(x, upper, lower, log_kt, b):
    return lower + (upper - lower) / (1 + np.exp(-b * (x - log_kt)))


print(" z      U       L      k_t[s/km]   B     chi2/n")
per_z = {}
for z in use:
    d = ratios[z]
    x, r, e = np.log(d["k"]), d["raw"], np.full(len(d["k"]), SIGMA)
    res = least_squares(lambda t: (logistic(x, *t) - r) / e, [r[-20:].mean(), 0.9, np.log(0.003), 3],
                        bounds=([0.8, 0.5, np.log(2e-4), 0.3], [1.1, 1.1, np.log(0.05), 30]))
    per_z[z] = res.x
    print(f"{z:.1f}  {res.x[0]:.4f}  {res.x[1]:.4f}  {np.exp(res.x[2]):.5f}  {res.x[3]:6.2f}  "
          f"{np.sum(res.fun ** 2):.0f}/{len(r)}")

# %%
def poly(c, y):
    return sum(ci * y ** i for i, ci in enumerate(c))


def make_logistic(orders):
    """orders: polynomial orders in y of (U, ln D, ln k_t, ln B), with L = U - D: D > 0
    and B > 0, so the curve always goes down toward low k. Starts from polynomials
    fitted to the per-z logistic fits."""
    sizes = [o + 1 for o in orders]

    def split(theta):
        parts, start = [], 0
        for s in sizes:
            parts.append(theta[start:start + s])
            start += s
        return parts

    def f(theta, x, y):
        cu, cd, ck, cb = split(theta)
        upper = poly(cu, y)
        return logistic(x, upper, upper - np.exp(poly(cd, y)), poly(ck, y), np.exp(poly(cb, y)))

    zz = np.array(list(per_z)) - 3.0
    pz = np.array(list(per_z.values()))
    targets = [pz[:, 0], np.log(np.maximum(pz[:, 0] - pz[:, 1], 1e-3)), pz[:, 2], np.log(pz[:, 3])]
    start = np.concatenate([np.polyfit(zz, tgt, o)[::-1] for tgt, o in zip(targets, orders)])
    return f, start


def make_poly(nx, ny):
    def f(theta, x, y):
        c = theta.reshape(nx + 1, ny + 1)
        return sum(c[i, j] * (x - np.log(0.01)) ** i * y ** j for i in range(nx + 1) for j in range(ny + 1))
    start = np.zeros((nx + 1) * (ny + 1))
    start[0] = 0.97
    return f, start


models = {}
for orders in [(2, 0, 0, 0), (2, 1, 0, 0), (2, 2, 0, 0), (2, 1, 1, 0), (2, 2, 1, 0),
               (2, 1, 0, 1), (2, 1, 0, 2), (2, 1, 1, 1), (2, 1, 1, 2), (2, 2, 1, 2), (2, 2, 2, 2),
               (3, 2, 2, 2), (2, 2, 2, 3), (3, 3, 3, 3)]:
    models["logistic U%d L%d kt%d B%d" % orders] = make_logistic(orders)
def make_plateau(nz):
    """Constant in k, polynomial of order nz in y = z - 3."""
    def f(theta, x, y):
        return poly(theta, y)
    start = np.zeros(nz + 1)
    start[0] = 0.97
    return f, start


for nz in (1, 2, 3, 4):
    models[f"plateau z{nz}"] = make_plateau(nz)
for nx, ny in [(2, 2), (3, 2), (3, 3), (4, 3), (5, 3)]:
    models[f"poly x{nx} y{ny}"] = make_poly(nx, ny)

results = {}
print(f"{'model':28s} n_par   chi2    BIC")
for name, (f, start) in models.items():
    res = least_squares(lambda t: (f(t, X, Y) - R) / E, start, max_nfev=20000, x_scale="jac")
    chi2 = np.sum(res.fun ** 2)
    results[name] = (f, res.x, chi2, chi2 + len(start) * np.log(len(R)))
    print(f"{name:28s} {len(start):3d}  {chi2:7.0f}  {results[name][3]:7.0f}")
best = min(results, key=lambda n: results[n][3])
print("best (BIC):", best)

# %%
fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True, sharey=True)
axes = axes.ravel()
kk = np.geomspace(3e-4, 0.1, 300)
CHOSEN = "logistic U2 L2 kt2 B2"  # through the data at every z (B and k_t evolve)
show = [CHOSEN, min((n for n in results if n.startswith("logistic")), key=lambda n: results[n][3])]
for ax, z in zip(axes, use):
    d = ratios[z]
    ax.errorbar(d["k"], d["raw"], d["raw_err"], fmt=".", ms=3, color="k", lw=0.5, label="nyx_3 / nyx_3_ic")
    ax.plot(kk, logistic(np.log(kk), *per_z[z]), color="0.6", lw=1, label="logistic at this z")
    for name, color in zip(dict.fromkeys(show), ("tab:red", "tab:green", "tab:purple")):
        f, theta = results[name][:2]
        ax.plot(kk, f(theta, np.log(kk), np.full_like(kk, z - 3)), color=color, lw=1, label=name)
    ax.plot(kk, ref_nyx_ic_correction(kk, [z])[0], color="tab:blue", ls="--", lw=1, label="C (Nyx team)")
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_title(f"z = {z}", fontsize=9)
for ax in axes[len(use):]:
    ax.axis("off")
axes[0].set_ylim(0.85, 1.03)
axes[0].legend(fontsize=6)
for ax in axes[-4:]:
    ax.set_xlabel("k [s/km]")
fig.suptitle("P1D(nyx_3, single-fluid IC) / P1D(nyx_3_ic, two-fluid IC) and fits")
fig.tight_layout()
fig.savefig("nyx_ic_ratio.png", dpi=110)

# %%
np.savez("nyx_ic_fit.npz", model=CHOSEN, theta=results[CHOSEN][1],
         note="see make_logistic / make_poly in nyx_ic_ratio.py; x = ln(k [s/km]), y = z - 3; "
              "single-fluid P1D = r x two-fluid P1D")

# %% [markdown]
# ## Corrections compared with the ratio
#
# * constant per z: one number per redshift, fitted to the ratio at every k;
# * plateau U(z): the high-k level of the chosen logistic (`single_fluid_ic`, form
#   "native_plateau");
# * the Nyx team's C (`ref_nyx_ic_correction`; the "nyx_team" form is 1 / C, the
#   same-mean-flux ratio, see below);
# * the logistic itself (form "native_logistic").
#
# chi2 with the same 1% error on every point.

# %%
from cup1d.p1ds.synthetic.single_fluid_ic import single_fluid_ic_ratio

PLATEAU = min((n for n in results if n.startswith("plateau")), key=lambda n: results[n][3])
print("plateau model (BIC):", PLATEAU, "coefficients of 1, (z-3), ...:", np.round(results[PLATEAU][1], 5))
forms = {f"{PLATEAU} (fit)": None, "plateau U(z) of the logistic": "native_plateau", "Nyx team C": "C",
         "logistic": "native_logistic"}
const = {z: float(results[PLATEAU][0](results[PLATEAU][1], 0.0, z - 3.0)) for z in use}
table = {name: [] for name in forms}
fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True, sharey=True)
axes = axes.ravel()
colors = dict(zip(forms, ("tab:green", "tab:red", "tab:blue", "0.5")))
short = dict(zip(forms, ("plateau fit", "U(z) logistic", "Nyx team C", "logistic")))
for ax, z in zip(axes, use):
    d = ratios[z]
    ax.errorbar(d["k"], d["raw"], d["raw_err"], fmt=".", ms=3, color="k", lw=0.5, label="nyx_3 / nyx_3_ic")
    for name, form in forms.items():
        def curve(kv):
            if form is None:
                return np.full_like(kv, const[z])
            if form == "C":  # the Nyx team's C itself (two-fluid / single-fluid at fixed IGM)
                return np.asarray(ref_nyx_ic_correction(kv, [z])[0])
            return single_fluid_ic_ratio(kv, z, form)
        model_k, model_d = curve(kk), curve(d["k"])
        table[name].append(np.sum(((d["raw"] - model_d) / SIGMA) ** 2))
        ax.plot(kk, model_k, color=colors[name], lw=1, ls="--" if name == "Nyx team C" else "-", label=name)
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_title(f"z = {z}", fontsize=9)
for ax in axes[len(use):]:
    ax.axis("off")
axes[0].set_ylim(0.85, 1.03)
axes[0].legend(fontsize=6)
for ax in axes[-4:]:
    ax.set_xlabel("k [s/km]")
fig.suptitle("P1D(nyx_3, single-fluid IC) / P1D(nyx_3_ic, two-fluid IC) and IC corrections")
fig.tight_layout()
fig.savefig("nyx_ic_corrections.png", dpi=110)

print("chi2 per z (1% errors)")
print("  z  " + "".join(f"{short[name]:>15s}" for name in forms) + "   plateau  U(z)")
for i, z in enumerate(use):
    print(f"{z:4.1f} " + "".join(f"{table[name][i]:15.1f}" for name in forms)
          + f"   {const[z]:.4f}  {single_fluid_ic_ratio([0.01], z, 'plateau')[0]:.4f}")
print("total" + "".join(f"{sum(table[name]):15.1f}" for name in forms))

# %% [markdown]
# ## Native vs matched mean flux vs the Nyx team's C
#
# Plateau (constant in k, quadratic in z) fitted to each version as above; and at
# z = 4.2, where most rescalings of the two runs have exactly the same (mF, T0,
# gamma), the ratio for every such pair, to see how it depends on the IGM.

# %%
def plateau_fit(version):
    k_ = np.concatenate([ratios[z]["k"] for z in use])
    y_ = np.concatenate([np.full(len(ratios[z]["k"]), z - 3.0) for z in use])
    r_ = np.concatenate([ratios[z][version] for z in use])
    keep = k_ > 0.003
    return np.polyfit(y_[keep], r_[keep], 2)[::-1]


plat = {v: plateau_fit(v) for v in ("raw", "matched")}
print(" z    native   matched   Nyx team C (k > 0.003, median)")
for z in use:
    d = ratios[z]
    hi = d["k"] > 0.003
    print(f"{z:.1f}   {np.median(d['raw'][hi]):.4f}   {np.median(d['matched'][hi]):.4f}   "
          f"{np.median(ref_nyx_ic_correction(d['k'][hi], [z])[0]):.4f}")
for v in plat:
    print(f"plateau ({v}, k > 0.003): " + " ".join(f"{c:+.5f}" for c in plat[v]))

fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True, sharey=True)
axes = axes.ravel()
for ax, z in zip(axes, use):
    d = ratios[z]
    ax.errorbar(d["k"], d["raw"], d["raw_err"], fmt=".", ms=3, color="k", lw=0.5, label="native (own mean flux)")
    ax.errorbar(d["k"], d["matched"], d["matched_err"], fmt=".", ms=3, color="tab:orange", lw=0.5,
                label="same mean flux (rescaling #1)")
    ax.plot(kk, ref_nyx_ic_correction(kk, [z])[0], color="tab:blue", ls="--", lw=1, label="C (Nyx team)")
    ax.plot(kk, 1 / np.asarray(ref_nyx_ic_correction(kk, [z])[0]), color="tab:blue", ls=":", lw=1, label="1 / C")
    ax.axhline(1, color="0.5", lw=0.5)
    ax.set_xscale("log")
    ax.set_title(f"z = {z}", fontsize=9)
for ax in axes[len(use):]:
    ax.axis("off")
axes[0].set_ylim(0.85, 1.06)
axes[0].legend(fontsize=6)
for ax in axes[-4:]:
    ax.set_xlabel("k [s/km]")
fig.suptitle("nyx_3 / nyx_3_ic: native vs same mean flux, and the Nyx team's C")
fig.tight_layout()
fig.savefig("nyx_ic_native_vs_matched.png", dpi=110)

# %%
z = 4.2
s_all, t_all = {}, {}
for e in archive.data:
    if abs(e["z"] - z) < 1e-3 and e["sim_label"] in ("nyx_3", "nyx_3_ic"):
        (s_all if e["sim_label"] == "nyx_3" else t_all).setdefault(e["ind_rescaling"], []).append(e)
fig, ax = plt.subplots(figsize=(7, 4.5))
for ind in sorted(s_all):
    if ind not in t_all:
        continue
    igm_s = [np.mean([r[q] for r in s_all[ind]]) for q in ("mF", "T0", "gamma")]
    igm_t = [np.mean([r[q] for r in t_all[ind]]) for q in ("mF", "T0", "gamma")]
    if max(abs(a / b - 1) for a, b in zip(igm_s, igm_t)) > 0.002:
        continue
    k = np.asarray(s_all[ind][0]["k_iMpc"]) / s_all[ind][0]["dkms_diMpc"]
    good = (k > 0.002) & (k < K_MAX)
    r = axis_mean(s_all[ind])[0][good] / axis_mean(t_all[ind])[0][good]
    ax.semilogx(k[good], r, lw=0.8, label=f"mF {igm_s[0]:.3f} T0 {igm_s[1]:.0f} g {igm_s[2]:.2f}")
ax.plot(kk, ref_nyx_ic_correction(kk, [z])[0], color="tab:blue", ls="--", lw=1.5, label="C (Nyx team)")
ax.axhline(1, color="0.5", lw=0.5)
ax.set_xlabel("k [s/km]")
ax.set_ylabel("nyx_3 / nyx_3_ic")
ax.set_title(f"z = {z}: pairs with the same (mF, T0, gamma)")
ax.legend(fontsize=5, ncol=2)
fig.tight_layout()
fig.savefig("nyx_ic_same_igm_z4.2.png", dpi=110)
