"""IGM histories of the fitted IGM truths of a mock vs those recorded in the simulation.

Each argument is ``label=path/to/igm_truth.json`` (from igm_truth.py); every fit
in each file is drawn (mF, T0, gamma, sigT, kF vs z), with the simulation's
recorded histories (black points) and the fits' chi2 in the legend.

    python scripts/validation/mocks_dr1cont/igm_truth_histories.py nyx_central \\
        4=$SCRATCH/igm_truth_jointcov/nyx_central/igm_truth.json \\
        8=$SCRATCH/igm_truth_jointcov_n8/nyx_central/igm_truth.json
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

QUANTITIES = [("mF", "mean flux"), ("T0", "T0 [1e4 K]"), ("gamma", "gamma"),
              ("kF_kms", "kF [s/km]")]


def main(sim, entries):
    fig, axes = plt.subplots(1, len(QUANTITIES), figsize=(15, 3.6))
    simulation = None
    for label, path in entries:
        results = json.loads(Path(os.path.expandvars(path)).read_text())
        simulation = results["simulation"]
        for fit in results["fits"]:
            z = np.asarray(fit["z"])
            for ax, (q, _) in zip(axes, QUANTITIES):
                ax.plot(z, fit["best_fit"][q], "-o", ms=3,
                        label=f"{fit['n_nodes']} nodes ({label}), chi2 {fit['chi2']:.1f}")
    zs = np.asarray(simulation["z"])
    sel = zs <= 4.3
    for ax, (q, name) in zip(axes, QUANTITIES):
        ax.plot(zs[sel], np.asarray(simulation[q], dtype=float)[sel], "ks", ms=5, label="simulation")
        ax.set_xlabel("z")
        ax.set_title(name, fontsize=10)
    axes[0].legend(fontsize=7)
    fig.suptitle(f"{sim}: fitted IGM truth (cosmology at the simulation's, "
                 "null contaminants) vs recorded in the simulation", fontsize=10)
    fig.tight_layout()
    out = Path(__file__).resolve().parent / f"igm_histories_{sim}.png"
    fig.savefig(out, dpi=110)
    print(f"RES {out}")


if __name__ == "__main__":
    main(sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]])
