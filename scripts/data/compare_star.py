#!/usr/bin/env python
"""Compare the Delta2_star--n_star posteriors of several cup1d chains.

Overlays the posteriors (figure) and tabulates the medians, 68 per cent
errors, their shifts with respect to the first run, the correlation and the
best-fit chi2 of each chain. Every run is put on the same footing: unblinded
with --unblind, otherwise blinded with the offsets of the first chain folder
(each chain is first unblinded with its own offsets, so runs blinded
differently still compare correctly).

A run can also be a published Gaussian constraint instead of a chain folder,
``gaussian:<name>``: ``gaussian:DESI_DR1`` is the DR1 paper result (the
Gaussian approximation of CH24_mpgcen_gpr/chain_7, no chain to copy), and
``gaussian:<key>`` any key of cup1d.postprocessing.literature.LITERATURE
(McDonald2005, PalanqueDelabrouille2015, Chabanier2019, Walther2024). Its
published (unblinded) means are blinded like the chains when needed; it has no
chi2.

Unblinded (--unblind), the flat As--ns prior of every chain, mapped to the
Delta2_star--n_star plane through its fiducial cosmology, is drawn as dotted
outlines (and use_star_priors, if set); --no_priors turns this off. Blinded
plots never show it: the prior edges would reveal the blinding offsets.

    OUT=~/Proyectos/projects/lya/data/out_DESI_DR1
    python scripts/data/compare_star.py \\
        gaussian:DESI_DR1 \\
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

from cup1d.inference.derived import has_star_samples
from cup1d.postprocessing.chains.products import chain_summary
from cup1d.postprocessing.io import save_figure
from cup1d.postprocessing.literature import DR1, LITERATURE, gaussian_constraint, load_blinding_dr1
from cup1d.postprocessing.posterior.samples import STAR_PARAMETERS, PosteriorSamples
from cup1d.postprocessing.posterior.star import plot_star_comparison, star_prior_regions


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="+",
                        help="chain folders or gaussian:<name> (the first one is the reference)")
    parser.add_argument("--labels", nargs="+", default=None, help="one legend label per run")
    parser.add_argument("--unblind", action="store_true", help="unblind every run")
    parser.add_argument("--no_priors", action="store_true",
                        help="do not draw the prior edges of the chains (only drawn unblinded)")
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


GAUSSIAN_PREFIX = "gaussian:"


def gaussian_function(run):
    """Function of cup1d.likelihood.marginal for a ``gaussian:<name>`` run, else None."""
    if not run.startswith(GAUSSIAN_PREFIX):
        return None
    name = run[len(GAUSSIAN_PREFIX):]
    known = {"DESI_DR1": DR1[0], **{key: value[0] for key, value in LITERATURE.items()}}
    if name not in known:
        raise ValueError(f"unknown Gaussian constraint {name!r}; options: {', '.join(known)}")
    return known[name]


def gaussian_label(run):
    """Legend label of a ``gaussian:<name>`` run."""
    name = run[len(GAUSSIAN_PREFIX):]
    return (DR1[1] if name == "DESI_DR1" else LITERATURE[name][1]) + " Gaussian"


def chain_priors(folder):
    """Prior regions of a chain (unblinded), or None when its manifest has no bounds."""
    try:
        return star_prior_regions(folder)
    except (KeyError, FileNotFoundError) as error:
        print(f"{folder}: prior edges not drawn ({error})")
        return None


def main():
    """Load the runs, plot them together and write the table."""
    arguments = parse_arguments()
    functions = [gaussian_function(run) for run in arguments.runs]
    labels = arguments.labels or [gaussian_label(run) if function else
                                  Path(run).parent.name + "/" + Path(run).name
                                  for run, function in zip(arguments.runs, functions)]
    if len(labels) != len(arguments.runs):
        raise ValueError("give one label per run")
    missing = [run for run, function in zip(arguments.runs, functions)
               if function is None and not has_star_samples(run)]
    if missing:
        raise FileNotFoundError("no chain (derived.npz or blobs.npy) in: " + ", ".join(missing)
                                + " (finished emcee runs only)")

    zero = {name: 0.0 for name in STAR_PARAMETERS}
    # published Gaussians are unblinded
    own = [zero if function else stored_offsets(run) for run, function in zip(arguments.runs, functions)]
    chains = [offsets for offsets, function in zip(own, functions) if function is None]
    frame = zero if arguments.unblind or not chains else chains[0]
    blinded = any(value != 0.0 for value in frame.values())
    runs = []
    for folder, function, offsets, label in zip(arguments.runs, functions, own, labels):
        # stored - own offsets = unblinded; + frame offsets = common footing
        shift = {name: offsets[name] - frame[name] for name in STAR_PARAMETERS}
        if function:
            runs.append(PosteriorSamples.star_from_gaussian(gaussian_constraint(function), offsets=shift,
                                                            blinded=blinded, label=label))
        else:
            runs.append(PosteriorSamples.star_from_cup1d_folder(folder, offsets=shift,
                                                                blinded=blinded, label=label))

    out = Path(arguments.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = "star_comparison" + ("_unblinded" if not blinded else "_blinded")
    priors = None
    if not blinded and not arguments.no_priors:
        priors = [None if function else chain_priors(folder)
                  for folder, function in zip(arguments.runs, functions)]
    fig = plot_star_comparison(runs, title="blinded" if blinded else None, priors=priors)
    save_figure(fig, os.fspath(out / stem), close=True)

    reference = {name: (runs[0].quantiles(name)[1],
                        0.5 * (runs[0].quantiles(name)[2] - runs[0].quantiles(name)[0]))
                 for name in STAR_PARAMETERS}
    header = (f"{'run':28s} {'Delta2_star':>18s} {'shift':>7s} {'n_star':>18s} {'shift':>7s} "
              f"{'r':>6s} {'chi2':>8s} {'ndeg':>5s} {'prob':>7s} {'samples':>9s}")
    lines = [("Blinded" if blinded else "Unblinded")
             + " star parameters: median and 68% half-width; shift = (median - first run) / "
             "68% half-width of the first run", header]
    for folder, function, run in zip(arguments.runs, functions, runs):
        cells = []
        for name in STAR_PARAMETERS:
            q = run.quantiles(name)
            median, error = q[1], 0.5 * (q[2] - q[0])
            shift = (median - reference[name][0]) / reference[name][1]
            cells.append(f"{median:9.4f} +- {error:6.4f} {shift:+7.2f}")
        r = run.correlation(list(STAR_PARAMETERS))[0, 1]
        if function:
            fit = f"{'-':>8s} {'-':>5s} {'-':>7s} {'Gaussian':>9s}"
        else:
            summary = chain_summary(folder, run, lnprob_max=-float(np.min(run.minuslogpost)))
            fit = (f"{summary['chi2']:8.2f} {summary['ndeg']:5d} {summary['prob_chi2']:7.3f} "
                   f"{len(run.weights):9d}")
        lines.append(f"{run.label[:28]:28s} {cells[0]} {cells[1]} {r:6.2f} {fit}")
    for run, regions in zip(runs, priors or []):
        for region in regions or []:
            polygon = region["polygon"]
            lines.append(f"{run.label[:28]:28s} {region['label']}: "
                         f"Delta2_star [{polygon[:, 0].min():.4f}, {polygon[:, 0].max():.4f}], "
                         f"n_star [{polygon[:, 1].min():.4f}, {polygon[:, 1].max():.4f}]")
    table = "\n".join(lines)
    print(table)
    (out / f"{stem}.txt").write_text(table + "\n")
    print(f"wrote {out / stem}.{{pdf,png,txt}}")


if __name__ == "__main__":
    main()
