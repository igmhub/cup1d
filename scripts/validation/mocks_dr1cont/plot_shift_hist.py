"""Distribution of the Delta2_star and n_star shifts of the 30 MPG hypercube mocks (in the training set).

Shifts (baseline minimum - truth) in units of the production forecast sigma (DR1 + hires, reference
chain). Overlaid: the fitted Gaussian, N(0, 1) (the scatter of one noisy data realisation), and the
scatter expected from the emulator error model alone, sigma_emu-induced = sqrt[(sigma_emux2^2 -
sigma_ref^2) / 3] (forecast chains with sigma_emu x1 and x2, i.e. emulator covariance x1 and x4; first
order in the emulator covariance). Shapiro-Wilk and Kolmogorov-Smirnov (against the fitted Gaussian)
test normality. The central-cosmology variants (central, seed, growth, neutrinos, curved, running,
reio) are marked below the axis.

Inputs: $SCRATCH/mock_table/<sim>_none_base.log. Run with env lace:
    python plot_shift_hist.py [--out DIR]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from plot_shift_vs_params import S, SIG_D, SIG_N, read_log

SIGMA = {"Delta2_star": (0.0428, 0.0437), "n_star": (0.0390, 0.0407)}  # reference, emulator error x2
VARIANTS = ["mpg_central", "mpg_seed", "mpg_growth", "mpg_neutrinos", "mpg_curved", "mpg_running", "mpg_reio"]


def emu_induced(name):
    ref, x2 = SIGMA[name]
    return np.sqrt(max(x2**2 - ref**2, 0) / 3) / ref


def main(out):
    hc = [read_log(f"{S}/mock_table/mpg_{i}_none_base.log") for i in range(30)]
    hc = np.array([v[2:] for v in hc if v is not None])
    var = {s: read_log(f"{S}/mock_table/{s}_none_base.log") for s in VARIANTS}
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.8))
    x = np.linspace(-4, 4, 400)
    bins = np.arange(-3.5, 3.51, 0.5)
    rows = []
    for j, (name, lab) in enumerate((("Delta2_star", r"$\Delta^2_\star$"), ("n_star", r"$n_\star$"))):
        ax, s = axs[j], hc[:, j]
        n, mu, sd = len(s), s.mean(), s.std(ddof=1)
        se = emu_induced(name)
        sw = stats.shapiro(s).pvalue
        ks = stats.kstest((s - mu) / sd, "norm").pvalue
        chi2_emu = np.sum(s**2) / se**2
        p_emu = stats.chi2.sf(chi2_emu, n)
        p_unit = stats.chi2.sf(np.sum(s**2), n)
        rows.append((name, n, mu, sd, np.sqrt(np.mean(s**2)), se, sw, ks, p_unit, p_emu))
        hcounts = ax.hist(s, bins=bins, color="#9ecae1", edgecolor="#08306b", label=f"MPG hypercube ({n} boxes)")[0]
        w = n * 0.5
        ax.plot(x, w * stats.norm.pdf(x, mu, sd), color="#08306b", lw=2, label=rf"fit: $\mu$ = {mu:+.2f}, $\sigma$ = {sd:.2f}")
        ax.plot(x, w * stats.norm.pdf(x, 0, 1), color="0.3", ls="--", lw=1.5, label=r"N(0, 1): one noisy realisation")
        ax.plot(x, w * stats.norm.pdf(x, 0, se), color="#c0392b", lw=1.5,
                label=rf"emulator error only: $\sigma$ = {se:.2f} (peak clipped)")
        for k, (sname, v) in enumerate(var.items()):
            if v is not None:
                ax.plot(v[2 + j], -0.35 - 0.0 * k, marker="|", ms=14, color="#e0702a", mew=2)
        ax.plot([], [], ls="", marker="|", ms=12, mew=2, color="#e0702a", label="central-cosmology variants")
        ax.axvline(0, color="0.6", lw=0.8)
        ax.set_xlim(-3.6, 3.6)
        ax.set_ylim(-0.7, 1.6 * max(hcounts.max(), w * stats.norm.pdf(0, mu, sd)))  # emulator-only peak clipped
        ax.set_xlabel(f"{lab} shift [forecast $\\sigma$]")
        ax.set_ylabel("boxes")
        ax.set_title(f"{lab}: Shapiro p = {sw:.2f}, KS p = {ks:.2f}", fontsize=11)
        ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/shift_hist_mpg.png", dpi=130, bbox_inches="tight")
    fig.savefig(f"{out}/shift_hist_mpg.pdf", bbox_inches="tight")
    print("param  n  mean  std  rms  sigma_emu_only  shapiro_p  ks_p  p(chi2|N(0,1))  p(chi2|emu only)")
    for r in rows:
        print(f"{r[0]:11s} {r[1]} {r[2]:+.2f} {r[3]:.2f} {r[4]:.2f} {r[5]:.2f} {r[6]:.2f} {r[7]:.2f} {r[8]:.3g} {r[9]:.3g}")
    for sname, v in var.items():
        print(f"{sname:14s} {v[2]:+.2f} {v[3]:+.2f}" if v else f"{sname} pending")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    main(ap.parse_args().out)
