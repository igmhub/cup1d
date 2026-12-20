"""Goodness of fit of a minimizer result: chi2 per data set and redshift, PTE, pulls vs k.

Prints the total chi2 with its probability to exceed (PTE, degrees of freedom
= data points - free parameters), the chi2 of each data set and redshift with
its number of points and PTE (each block on its own, so these are only
indicative), and the mean and rms of the normalized residuals
(data - model) / sigma in bands of k, where a misfit at high k would show.

Usage (from the cup1d repository)::

    python scripts/data/chi2_breakdown.py <chain_N or minimizer_results.npy>

sigma is the square root of the diagonal of the per-redshift covariance used
in the fit (data, emulator and any extra covariance). With analytic
marginalization the per-block chi2 are those of the conditional best fit, and
the residuals do not include the marginalized amplitudes.
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
from scipy.stats import chi2 as chi2_dist


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("result")
    parser.add_argument("--k_bands", default="0,0.005,0.01,0.02,0.035,0.05,0.07",
                        help="edges of the k bands (s/km) of the residual summary")
    arguments = parser.parse_args()

    from cup1d.inference import Analysis

    path = Path(arguments.result)
    if path.is_dir():
        path = path / "minimizer_results.npy"
    analysis = Analysis.from_results(str(path))
    fitter, like = analysis.fitter, analysis.like
    point = {name: fitter.mle[name]["value"] for name in fitter.mle}
    total, blocks = like.get_chi2(point, return_all=True)
    model, _ = like.get_p1d_kms(point)

    n_par = len(like.free_params)
    n_data = 0
    rows = []
    pulls = {}
    edges = np.array([float(x) for x in arguments.k_bands.split(",")])
    for key, chi2_z in blocks.items():
        data = like.data[key]
        for iz, z in enumerate(data.z):
            k = np.asarray(data.k_ikms[iz])
            n = len(k)
            n_data += n
            value = float(np.asarray(chi2_z)[iz])
            rows.append((key, z, n, value, chi2_dist.sf(value, n)))
            sigma = np.sqrt(np.diag(np.asarray(like.cov_P1D_kms[key][iz])))
            pull = (np.asarray(data.P1D_kms[iz]) - np.asarray(model[key][iz])) / sigma
            pulls.setdefault(key, []).append((k, pull))

    dof = n_data - n_par
    print(f"{path}")
    print(f"total chi2 {total:.2f}, {n_data} points, {n_par} free parameters, "
          f"{dof} dof, chi2/dof {total / dof:.3f}, PTE {chi2_dist.sf(total, dof):.3f}")
    print("\nper data set and redshift (each block alone; indicative):")
    print(f"  {'data set':<16} {'z':>5} {'n':>4} {'chi2':>8} {'chi2/n':>7} {'PTE':>7}")
    for key, z, n, value, pte in rows:
        flag = "  <-- PTE < 0.01" if pte < 0.01 else ""
        print(f"  {key:<16} {z:5.2f} {n:4d} {value:8.2f} {value / n:7.2f} {pte:7.3f}{flag}")
    block_sum = sum(r[3] for r in rows)
    print(f"  sum of the blocks {block_sum:.2f} (total {total:.2f}): the total also counts the cross-redshift and "
          "cross-data-set emulator covariance (emu_cov_type full), which the blocks leave out")
    for key in blocks:
        chi2_key = sum(r[3] for r in rows if r[0] == key)
        n_key = sum(r[2] for r in rows if r[0] == key)
        print(f"  {key:<16} total {chi2_key:.2f} for {n_key} points")

    print("\nnormalized residuals (data - model) / sigma in k bands (all z):")
    for key, items in pulls.items():
        k = np.concatenate([a for a, _ in items])
        pull = np.concatenate([b for _, b in items])
        print(f"  {key}")
        for lo, hi in zip(edges[:-1], edges[1:]):
            sel = (k >= lo) & (k < hi)
            if sel.sum() == 0:
                continue
            print(f"    k {lo:.3f}-{hi:.3f} s/km: n {sel.sum():4d}, mean {pull[sel].mean():+.2f}, "
                  f"rms {pull[sel].std():.2f}, mean / (1/sqrt n) {pull[sel].mean() * np.sqrt(sel.sum()):+.1f}")


if __name__ == "__main__":
    main()
