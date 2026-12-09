"""Precision of the Monte Carlo cosmic-variance covariance vs number of realizations.

Compares covariances of ``cv_covariance.py`` run with different seeds and
numbers of realizations (same configuration): diagonal, leading eigenvalues,
and chi2 of fixed vectors with the data errors added (diagonal of
``data_sigma``), the quantity a fit sees.

Usage::

    python scripts/validation/cosmic_variance/cv_convergence.py ref.npz other1.npz [other2.npz ...]

The first file is the reference (the largest number of realizations).
"""

import argparse

import numpy as np


def load(path):
    data = np.load(path, allow_pickle=True)
    return {"cov": data["cov"], "sigma": data["data_sigma"], "n": int(data["n_real"]),
            "mock": data["mock"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("files", nargs="+")
    arguments = parser.parse_args()
    runs = [load(f) for f in arguments.files]
    ref = runs[0]
    total_ref = ref["cov"] + np.diag(ref["sigma"] ** 2)
    rng = np.random.default_rng(1)
    # test vectors: draws from the reference total covariance (typical residuals)
    root = np.linalg.cholesky(total_ref)
    vectors = rng.standard_normal((2000, len(ref["sigma"]))) @ root.T
    diag_ref = np.diag(ref["cov"])
    eig_ref = np.sort(np.linalg.eigvalsh(ref["cov"]))[::-1]
    print(f"reference: {arguments.files[0]} ({ref['n']} realizations)")
    print(f"  sigma_CV / sigma_data: median {np.median(np.sqrt(diag_ref) / ref['sigma']):.3f}, "
          f"max {np.max(np.sqrt(diag_ref) / ref['sigma']):.3f}")
    print(f"  leading eigenvalues / largest: {np.round(eig_ref[:8] / eig_ref[0], 4)}")
    chi2_ref = np.einsum("ij,ij->i", vectors, np.linalg.solve(total_ref, vectors.T).T)
    for path, run in zip(arguments.files[1:], runs[1:]):
        weight = diag_ref > 0.01 * diag_ref.max()
        ratio = np.diag(run["cov"])[weight] / diag_ref[weight]
        eig = np.sort(np.linalg.eigvalsh(run["cov"]))[::-1]
        total = run["cov"] + np.diag(run["sigma"] ** 2)
        chi2 = np.einsum("ij,ij->i", vectors, np.linalg.solve(total, vectors.T).T)
        rel = chi2 / chi2_ref - 1
        print(f"{path} ({run['n']} realizations)")
        print(f"  diagonal / reference - 1 (bins with sigma_CV^2 > 1% of max): "
              f"rms {np.std(ratio - 1):.3f}, mean {np.mean(ratio - 1):+.3f}; "
              f"expected rms sqrt(2/N) = {np.sqrt(2 / run['n']):.3f}")
        print(f"  leading eigenvalues / reference - 1: {np.round(eig[:5] / eig_ref[:5] - 1, 3)}")
        print(f"  chi2 of typical residuals (total covariance): mean shift {np.mean(chi2 - chi2_ref):+.3f} "
              f"(chi2 ~ {np.mean(chi2_ref):.0f}), rms of chi2 / chi2_ref - 1 {np.std(rel):.2e}")


if __name__ == "__main__":
    main()
