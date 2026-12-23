"""Posteriors minus truth of the base3 (2026-12-20 baseline) forecast and mock chains.

Same figures as scripts/validation/mock_recovery/plot_mock_recovery.py (contours in absolute units and in forecast
sigma, shifts), for the chains of scripts/validation/baseline_mocks/ (jobs in $SCRATCH/baseline_mocks/jobs.txt):

    python scripts/validation/baseline_mocks/plot_recovery.py [--out $SCRATCH/baseline_mocks/recovery]
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from cup1d.postprocessing.mock_recovery import MockRecoveryPlotter  # noqa: E402

S = os.environ.get("SCRATCH", "/pscratch/sd/j/jjchaves")
O = f"{S}/out_DESI_DR1"
TAIL = "DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg7a_base3/chain_1"
FORECAST = ("DR1 + hires forecast",
            f"{O}/forecast_DESIY1_QMLE3__forecast_Karacayli2022/global_opt/mpgcen_forest_mpg7a_base3/chain_1")


def mock(sim):
    return f"{O}/mock_{sim}_base3/{TAIL}"


GROUPS = {
    "mpg": {s: mock(s) for s in ("mpg_central", "mpg_seed", "mpg_reio")},
    "mpg_cosmologies": {s: mock(s) for s in ("mpg_neutrinos", "mpg_running", "mpg_curved", "mpg_growth")},
    "nyx": {s: mock(s) for s in ("nyx_central", "nyx_seed", "nyx_avg", "nyx_cgan_base", "nyx_cgan_val")},
    "other_codes": {s: mock(s) for s in ("sherwood", "accel2")},
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", default=f"{S}/baseline_mocks/recovery")
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tables = {}
    groups = {"forecast": {}, **GROUPS}
    for group, folders in groups.items():
        plotter = MockRecoveryPlotter.from_folders(folders or {FORECAST[0]: FORECAST[1]}, reference=FORECAST)
        if plotter.missing:
            print(f"{group}: missing, skipped: {', '.join(plotter.missing)}")
        for in_sigma in (False, True):
            ax = plotter.plot_contours(in_sigma=in_sigma)
            name = f"{args.out}/{group}_contours{'_sigma' if in_sigma else ''}"
            ax.figure.tight_layout()
            ax.figure.savefig(f"{name}.png", dpi=150)
            plt.close(ax.figure)
        axes = plotter.plot_shifts()
        axes[0].figure.tight_layout()
        axes[0].figure.savefig(f"{args.out}/{group}_shifts.png", dpi=150)
        plt.close(axes[0].figure)
        tables[group] = plotter.table()
        tables[group + "_sigma"] = list(plotter.sigma)
        print(f"== {group} (sigma = {plotter.sigma[0]:.4f}, {plotter.sigma[1]:.4f})")
        for row in tables[group]:
            print(f"  {row['label']:24s} D2*: {row['Delta2_star_shift']:+.4f} ({row['Delta2_star_nsigma']:+.2f} sigma, "
                  f"width {row['Delta2_star_std']:.4f})  n*: {row['n_star_shift']:+.4f} ({row['n_star_nsigma']:+.2f} sigma, "
                  f"width {row['n_star_std']:.4f})  steps/tau {row['steps_over_tau']}")
    json.dump(tables, open(f"{args.out}/shifts.json", "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
