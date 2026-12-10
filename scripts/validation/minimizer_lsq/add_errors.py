"""Add the MLE errors (Gauss-Newton covariance, used to start the emcee walkers) to least-squares results.

Usage: python scripts/validation/minimizer_lsq/add_errors.py <minimizer_results.npy> [...]
Each file is rebuilt with Analysis.from_results, fitter.estimate_mle_errors() is run at its minimum, and the
result is saved back in the same folder.
"""
import contextlib, io, os, sys
from pathlib import Path

from cup1d.inference import Analysis

for f in sys.argv[1:]:
    with contextlib.redirect_stdout(io.StringIO()):
        analysis = Analysis.from_results(f)
    fitter = analysis.fitter
    fitter.estimate_mle_errors()
    fitter.save_directory = str(Path(f).parent)
    fitter.save_minimizer_results()
    print(f"{f}: chi2 {fitter.mle_chi2:.3f}, errors added", flush=True)
