"""Minimize one configuration starting from a given IC file (e.g. the best fit of a run with more nodes).

    python restart_from_ic.py <config.yaml> <ic_file.npy>

The IC file (written by scripts/data/save_ic.py --output ...) is interpolated onto this configuration's
redshift nodes by Likelihood.set_ic_global, as for the package IC files. Prints the chi2 at that starting point
before minimizing ("chi2 at the IC start"), then minimizes as scripts/data/data_sampler.py --stage minimize (new
chain_N of the configuration's out_folder; a saved fit there is ignored).

Written for the forest_mpg7a node scan (2026-12-20): a fit with 7 nodes contains the 4-node knots; its best fit read
at 3, 4 or 5 nodes tests whether the fewer-node minimizers stop above their true minimum.
"""

import os
import sys

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np

from cup1d.configuration import Args
from cup1d.inference import Analysis


def main(config, ic_file):
    args = Args.from_yaml(config, verbose=False)
    analysis = Analysis(args, out_folder=args.out_folder)
    like = analysis.fitter.like
    like.set_ic_global(ic_file, verbose=True)
    pars = analysis.fitter.initial_parameters()
    names = list(like.free_param_names)
    cube = np.array([analysis.fitter.value_in_cube(n, pars[n]["value"]) for n in names])
    print(f"chi2 at the IC start: {analysis.fitter.get_chi2(np.clip(cube, 0, 1)):.4f}", flush=True)
    analysis.run_minimizer(pars, restart=True, estimate_errors=True)
    print(f"Minimizer done: chi2 = {analysis.fitter.mle_chi2:.2f}, results in {analysis.fitter.save_directory}",
          flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
