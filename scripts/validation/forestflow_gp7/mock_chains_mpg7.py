"""forest_mpg7 and forest_mpg_gp chains of the DR1+hires dr1cont MPG mocks: posterior - truth and IGM histories.

Figures (in --out):
  star_shifts[_sigma].png  Delta2_star, n_star posterior minus truth, one panel per mock (mpg_central, mpg_seed,
                           mpg_reio), forest_mpg7 against forest_mpg_gp chains of the same baseline;
  igm_vs_truth.png         mean flux, T0, gamma, kF posterior bands of both against the simulation, one row per mock;
  shifts.json              table of the shifts (chains of both, forest_mpg_gp minimizers).

    python scripts/validation/forestflow_gp7/mock_chains_mpg7.py [--out $SCRATCH/ff_small_scales/mpg7/figures]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from cup1d.postprocessing.mock_recovery import MockRecoveryPlotter  # noqa: E402

S = os.environ.get("SCRATCH", "/pscratch/sd/j/jjchaves")
MOCKS = ("mpg_central", "mpg_seed", "mpg_reio")
GP_CHAIN = {"mpg_central": 2, "mpg_seed": 1, "mpg_reio": 1}  # the forest_mpg_gp chains of the 2026-12-18 baseline
EMULATORS = (("forest_mpg7", "C0"), ("forest_mpg_gp", "C1"))


def chain_folder(sim, emulator):
    return folder(sim, emulator, GP_CHAIN[sim] if emulator == "forest_mpg_gp" else 1)


def folder(sim, emulator, chain=1):
    return f"{S}/out_DESI_DR1/mock_{sim}_dr1cont/DESIY1_QMLE3__Karacayli2022/global_opt/{emulator}/chain_{chain}"


def minimizer_shift(sim, emulator):
    """Delta2_star, n_star best fit minus truth and exact-Hessian error of a minimizer (its log and results)."""
    log = open(f"{S}/ff_small_scales/mpg7/logs/min_{emulator}_{sim}.log").read().splitlines()
    start = max(i for i, line in enumerate(log) if line.startswith("MLE, Truth"))
    chain = [line for line in log if line.startswith("Minimizer done")][-1].rsplit("chain_", 1)[1]
    errors = np.load(f"{folder(sim, emulator, chain)}/minimizer_results.npy",
                     allow_pickle=True).item()["fit"]["mle_cosmo_errors"]
    out = {}
    for line in log[start + 1:start + 3]:
        name, best, truth, _ = line.split()
        out[name] = {"shift": float(best) - float(truth), "std": float(errors[name])}
    return out


def igm_figure(out):
    from cup1d.inference import Analysis
    from cup1d.postprocessing.posterior import PosteriorPlotter
    from cup1d.postprocessing.posterior import histories

    quantities = (("mF", r"$\bar F$"), ("T0", r"$T_0\,[10^4\,\mathrm{K}]$"), ("gamma", r"$\gamma$"),
                  ("kF_kms", r"$k_F\,[\mathrm{s\,km^{-1}}]$"))
    fig, axes = plt.subplots(len(MOCKS), len(quantities), figsize=(16, 3.4 * len(MOCKS)), sharex=True)
    for row, sim in enumerate(MOCKS):
        for emulator, color in EMULATORS:
            analysis = Analysis.from_results(f"{chain_folder(sim, emulator)}/sampler_results.npy")
            plotter = PosteriorPlotter.from_analysis(analysis)
            z = np.linspace(*plotter.z_range, 60)
            bands = histories.igm_histories(plotter.igm, plotter.draws.columns(), z)
            for col, (quantity, label) in enumerate(quantities):
                ax = axes[row, col]
                values = bands[quantity]
                if emulator == "forest_mpg7":  # filled 68 and 95%
                    for (lo, hi), alpha in (((2.5, 97.5), 0.2), ((16, 84), 0.45)):
                        ax.fill_between(z, *np.percentile(values, [lo, hi], axis=0), color=color, alpha=alpha, lw=0)
                else:  # 68% outline
                    for edge in np.percentile(values, [16, 84], axis=0):
                        ax.plot(z, edge, color=color, lw=1.2, ls="--")
                ax.plot(z, np.median(values, axis=0), color, lw=1.5, label=f"{emulator} (68%)" if col == 0 else None)
        for col, (quantity, label) in enumerate(quantities):
            ax = axes[row, col]
            if plotter.truth is not None:
                histories.draw_truth(ax, quantity, plotter.truth, label="Simulation" if col == 0 else None)
            if row == 0:
                ax.set_title(label)
            if row == len(MOCKS) - 1:
                ax.set_xlabel("$z$")
        axes[row, 0].set_ylabel(sim, fontsize=13)
        axes[row, 0].legend(fontsize=9, loc="best")
    fig.tight_layout()
    fig.savefig(f"{out}/igm_vs_truth.png", dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=f"{S}/ff_small_scales/mpg7/figures")
    parser.add_argument("--skip_igm", action="store_true")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # sigma: posterior widths of the forest_mpg7 mpg_central chain (the reference of the shifts in sigma)
    plotters = {sim: MockRecoveryPlotter.from_folders({emu: chain_folder(sim, emu) for emu, _ in EMULATORS})
                for sim in MOCKS}
    central = plotters["mpg_central"].runs[0]
    sigma = tuple(np.std(central.samples, axis=0))
    table = {"chains": {}, "forest_mpg_gp minimizers": {}}
    for sim, plotter in plotters.items():
        plotter.sigma = sigma
        if plotter.missing:
            print(sim, "missing chains:", plotter.missing)
        table["chains"][sim] = plotter.table()
        table["forest_mpg_gp minimizers"][sim] = minimizer_shift(sim, "forest_mpg_gp")
    for in_sigma in (False, True):
        fig, axes = plt.subplots(1, len(MOCKS), figsize=(6.2 * len(MOCKS), 5.6), sharex=True, sharey=True)
        for ax, (sim, plotter) in zip(axes, plotters.items()):
            plotter.plot_contours(ax=ax, in_sigma=in_sigma, fill=True, fontsize=14)
            ax.set_title(sim, fontsize=15)
        fig.tight_layout()
        fig.savefig(f"{args.out}/star_shifts{'_sigma' if in_sigma else ''}.png", dpi=130)
        plt.close(fig)
    json.dump(table, open(f"{args.out}/shifts.json", "w"), indent=1, default=float)
    for sim, rows in table["chains"].items():
        for row in rows:
            print(f"{sim:12s} {row['label']:14s} D2*: {row['Delta2_star_shift']:+.4f} (sd {row['Delta2_star_std']:.4f})"
                  f"  n*: {row['n_star_shift']:+.4f} (sd {row['n_star_std']:.4f})  steps/tau {row['steps_over_tau']}")
    if not args.skip_igm:
        igm_figure(args.out)


if __name__ == "__main__":
    main()
