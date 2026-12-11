"""Posteriors minus truth of the production mock and forecast chains (DR1-paper style).

Two figures, each in absolute units and in forecast sigma, plus the shifts:
  forecasts: DR1 + hires forecast (reference), with nyx_central's cosmic variance x1 and x4,
             and with the emulator error doubled;
  mocks:     mpg_central, mpg_seed; mpg_variations, nyx, other_codes: least-squares production chains
             (scripts/validation/minimizer_lsq/chains_*.txt; Nyx, CGAN and ACCEL2 with their cosmic variance).
  Running chains are skipped.
Rerun when more chains finish:
  python scripts/validation/mock_recovery/plot_mock_recovery.py [--out $SCRATCH/mock_recovery]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cup1d.postprocessing.mock_recovery import MockRecoveryPlotter  # noqa: E402

S = os.environ.get("SCRATCH", "/pscratch/sd/j/jjchaves")
TAIL = "global_opt/forest_mpg_gp/chain_1"
FORECAST = ("DR1 + hires forecast",
            f"{S}/forecasts_hcdtest/sq_dr1cont_DESIY1_QMLE3__Karacayli2022/forecast_DESIY1_QMLE3__forecast_Karacayli2022/{TAIL}")
HERE = os.path.dirname(os.path.abspath(__file__))


def chain_list(*names):
    """``{label: folder}`` of the least-squares production chains (minimizer_lsq/chains_*.txt)."""
    folders = {}
    for name in names:
        with open(os.path.join(HERE, "..", "minimizer_lsq", name)) as handle:
            for line in handle:
                if line.strip():
                    label, folder = line.split()
                    folders[label] = folder
    return folders


LSQ = chain_list("chains_production.txt", "chains_frontier.txt")
GROUPS = {
    "forecasts": {
        "cosmic variance x1": f"{S}/forecasts_cv/x1/forecast_DESIY1_QMLE3__forecast_Karacayli2022/{TAIL}",
        "cosmic variance x4": f"{S}/forecasts_cv/x4/forecast_DESIY1_QMLE3__forecast_Karacayli2022/{TAIL}",
        "emulator error x2": f"{S}/forecasts_cv/emux2/forecast_DESIY1_QMLE3__forecast_Karacayli2022/{TAIL}",
    },
    "mocks": {
        "mpg_central": f"{S}/mocks_dr1cont/mpg_central@DESIY1_QMLE3__mpg_central@Karacayli2022/{TAIL}",
        "mpg_seed": f"{S}/mocks_dr1cont/mpg_seed@DESIY1_QMLE3__mpg_seed@Karacayli2022/{TAIL}",
    },
    "mpg_variations": {k: LSQ[k] for k in ("mpg_curved", "mpg_growth", "mpg_neutrinos", "mpg_reio", "mpg_running")},
    "nyx": {k: LSQ[k] for k in ("nyx_central", "nyx_seed", "nyx_cgan_base", "nyx_cgan_val")},
    "other_codes": {"sherwood": LSQ["sherwood"], "accel2 l160_r25": LSQ["accel2_l160_r25"],
                    "accel2 l320_r50": LSQ["accel2_l320_r50"]},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=f"{S}/mock_recovery")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tables = {}
    for group, folders in GROUPS.items():
        plotter = MockRecoveryPlotter.from_folders(folders, reference=FORECAST)
        if plotter.missing:
            print(f"{group}: still running, skipped: {', '.join(plotter.missing)}")
        for in_sigma in (False, True):
            ax = plotter.plot_contours(in_sigma=in_sigma)
            name = f"{args.out}/{group}_contours{'_sigma' if in_sigma else ''}"
            ax.figure.tight_layout()
            for ext in ("png", "pdf"):
                ax.figure.savefig(f"{name}.{ext}", dpi=150)
            plt.close(ax.figure)
        axes = plotter.plot_shifts()
        axes[0].figure.tight_layout()
        for ext in ("png", "pdf"):
            axes[0].figure.savefig(f"{args.out}/{group}_shifts.{ext}", dpi=150)
        plt.close(axes[0].figure)
        tables[group] = plotter.table()
        print(f"== {group} (sigma = {plotter.sigma[0]:.4f}, {plotter.sigma[1]:.4f})")
        for row in tables[group]:
            print(f"  {row['label']:24s} D2*: {row['Delta2_star_shift']:+.4f} ({row['Delta2_star_nsigma']:+.2f} sigma, "
                  f"width {row['Delta2_star_std']:.4f})  n*: {row['n_star_shift']:+.4f} ({row['n_star_nsigma']:+.2f} sigma, "
                  f"width {row['n_star_std']:.4f})  steps/tau {row['steps_over_tau']}")
    json.dump(tables, open(f"{args.out}/shifts.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
