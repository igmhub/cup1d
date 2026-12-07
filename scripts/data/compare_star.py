#!/usr/bin/env python
"""Compare the Delta2_star--n_star posteriors of several cup1d chains.

Overlays the posteriors (figure) and tabulates the medians, 68 per cent
errors, their shifts with respect to the first run, the correlation and the
best-fit chi2 of each chain. Every run is put on the same footing: unblinded
with --unblind, otherwise blinded with the offsets of the first run (each
chain is first unblinded with its own offsets, so runs blinded differently
still compare correctly).

    OUT=~/Proyectos/projects/lya/data/out_DESI_DR1
    python scripts/data/compare_star.py \\
        $OUT/DESIY1_QMLE3/global_opt/CH24_mpgcen_gpr/chain_7 \\
        $OUT/DESIY1_QMLE3/global_opt/forest_mpg_gp/chain_N \\
        $OUT/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_N \\
        --labels "DR1 LaCE (paper)" "DR1 ForestFlow" "DR1+hires ForestFlow" \\
        --out $OUT/star_comparison [--unblind]
"""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np

from cup1d.postprocessing.chains.products import chain_summary
from cup1d.postprocessing.io import save_figure
from cup1d.postprocessing.literature import load_blinding_dr1
from cup1d.postprocessing.posterior.samples import STAR_PARAMETERS, PosteriorSamples
from cup1d.postprocessing.posterior.star import plot_star_comparison


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+", help="chain folders (the first one is the reference)")
    parser.add_argument("--labels", nargs="+", default=None, help="one legend label per run")
    parser.add_argument("--unblind", action="store_true", help="unblind every run")
    parser.add_argument("--out", default="star_comparison", help="output folder")
    return parser.parse_args()


def stored_offsets(folder):
    """Blinding offsets added to the stored star parameters of a chain.

    Recorded in ``sampler_results.npy`` by recent runs; older chains (and the
    DR1 paper chain) fit DESI DR1 data, blinded with the DR1 offsets.
    """
    manifest = Path(folder) / "sampler_results.npy"
    if manifest.is_file():
        recorded = np.load(manifest, allow_pickle=True).item().get("blinding")
        if recorded is not None:
            return {name: float(recorded.get(name, 0.0)) for name in STAR_PARAMETERS}
    print(f"{folder}: no blinding offsets recorded, assuming the DESI DR1 ones")
    dr1 = load_blinding_dr1()
    return {name: float(dr1[name]) for name in STAR_PARAMETERS}


def main():
    """Load the runs, plot them together and write the table."""
    arguments = parse_arguments()
    labels = arguments.labels or [Path(run).parent.name + "/" + Path(run).name for run in arguments.runs]
    if len(labels) != len(arguments.runs):
        raise ValueError("give one label per run")
    missing = [run for run in arguments.runs if not (Path(run) / "blobs.npy").is_file()]
    if missing:
        raise FileNotFoundError("no chain (blobs.npy) in: " + ", ".join(missing)
                                + " (finished emcee runs only)")

    own = [stored_offsets(run) for run in arguments.runs]
    frame = ({name: 0.0 for name in STAR_PARAMETERS} if arguments.unblind else own[0])
    blinded = any(value != 0.0 for value in frame.values())
    runs = []
    for folder, offsets, label in zip(arguments.runs, own, labels):
        # stored - own offsets = unblinded; + frame offsets = common footing
        shift = {name: offsets[name] - frame[name] for name in STAR_PARAMETERS}
        runs.append(PosteriorSamples.star_from_cup1d_folder(folder, offsets=shift, blinded=blinded,
                                                            label=label))

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "star_comparison" + ("_unblinded" if not blinded else "_blinded")
    fig = plot_star_comparison(runs, title="blinded" if blinded else None)
    save_figure(fig, os.fspath(out / stem), close=True)

    reference = {name: (runs[0].quantiles(name)[1],
                        0.5 * (runs[0].quantiles(name)[2] - runs[0].quantiles(name)[0]))
                 for name in STAR_PARAMETERS}
    header = (f"{'run':28s} {'Delta2_star':>18s} {'shift':>7s} {'n_star':>18s} {'shift':>7s} "
              f"{'r':>6s} {'chi2':>8s} {'ndeg':>5s} {'prob':>7s} {'samples':>9s}")
    lines = [("Blinded" if blinded else "Unblinded")
             + " star parameters: median and 68% half-width; shift = (median - first run) / "
             "68% half-width of the first run", header]
    for folder, run in zip(arguments.runs, runs):
        cells = []
        for name in STAR_PARAMETERS:
            q = run.quantiles(name)
            median, error = q[1], 0.5 * (q[2] - q[0])
            shift = (median - reference[name][0]) / reference[name][1]
            cells.append(f"{median:9.4f} +- {error:6.4f} {shift:+7.2f}")
        summary = chain_summary(folder, run, lnprob_max=-float(np.min(run.minuslogpost)))
        r = run.correlation(list(STAR_PARAMETERS))[0, 1]
        lines.append(f"{run.label[:28]:28s} {cells[0]} {cells[1]} {r:6.2f} {summary['chi2']:8.2f} "
                     f"{summary['ndeg']:5d} {summary['prob_chi2']:7.3f} {len(run.weights):9d}")
    table = "\n".join(lines)
    print(table)
    (out / f"{stem}.txt").write_text(table + "\n")
    print(f"wrote {out / stem}.{{pdf,png,txt}}")


if __name__ == "__main__":
    main()
