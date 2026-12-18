"""Profiles of the HCD amplitudes (profile_hcd.py outputs) in one figure: Delta chi2 against u = ln(A + 1e-3),
with the amplitude A on a top axis, the detectability A_det (Delta chi2 = 1, detectability.py) and
candidate floors.

    python plot_profiles.py out.png label1=file1.npz [label2=file2.npz ...]
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from cup1d.utils.otypes import SOFT_FLOOR

A_DET = {"LLS": 1.0e-2, "sub-DLA": 3.2e-3, "small DLA": 1.3e-3, "large DLA": 1.6e-3}


def main():
    out = sys.argv[1]
    entries = [arg.split("=", 1) for arg in sys.argv[2:]]
    fig, axes = plt.subplots(1, len(entries), figsize=(4.2 * len(entries), 4.0), sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, (label, path) in zip(axes, entries):
        prof = np.load(path)
        u, d = prof["u"], prof["delta_chi2"]
        ax.plot(u, d, "o-", color="red")
        ax.plot([prof["u_best"]], [0], "*", color="red", ms=12)
        # running minimum from the low end: the minimizer only gives upper bounds of the profile
        ax.axhline(1, color="0.6", lw=0.8, ls="--")
        ax.axhline(4, color="0.6", lw=0.8, ls="--")
        if label in A_DET:
            ud = np.log(A_DET[label] + SOFT_FLOOR)
            ax.axvline(ud, color="0.4", ls=":", lw=1)
            ax.text(ud, 0.97, r" $A_{\rm det}$", transform=ax.get_xaxis_transform(), va="top", fontsize=9)
        ax.set_title(label)
        ax.set_xlabel(r"$u = \ln(A + 10^{-3})$")
        top = ax.secondary_xaxis("top", functions=(lambda x: np.exp(x) - SOFT_FLOOR,
                                                   lambda a: np.log(np.clip(a, 1e-12, None) + SOFT_FLOOR)))
        top.set_xticks([0, 0.01, 0.05, 0.2, 0.5])
        top.set_xticklabels(["0", "0.01", "0.05", "0.2", "0.5"], fontsize=8)
        top.set_xlabel("A", fontsize=9)
    axes[0].set_ylabel(r"profile $\chi^2 - \chi^2_{\rm best}$ (others re-minimized)")
    axes[0].set_ylim(-0.5, 12)
    fig.savefig(out, dpi=120)
    print("wrote", out)


if __name__ == "__main__":
    main()
