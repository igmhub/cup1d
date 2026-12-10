"""Why does least squares stop early? Restart it from its own end point, with several settings.

Least squares only (cup1d's ``Likelihood.whitened_residuals`` and ``least_squares_minimize``), from
the default start of the minimize stage (``Fitter.initial_parameters``). Each variant runs up to
``--rounds`` times, each round from the previous end; per round: chi2, SciPy's stop reason, steps,
likelihood calls, calls on the hull wall, parameters at the prior bounds.

  python scripts/validation/minimizer_lsq/lsq_restarts.py configs/mocks/mpg_reio/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml
"""
import argparse
import contextlib
import io
import os

import numpy as np
from scipy.optimize import least_squares

VARIANTS = {
    "default (2-point, diff_step 1e-3)": dict(jac="2-point", diff_step=1e-3, hull=True),
    "diff_step 1e-2": dict(jac="2-point", diff_step=1e-2, hull=True),
    "3-point Jacobian": dict(jac="3-point", diff_step=1e-3, hull=True),
    "no hull wall": dict(jac="2-point", diff_step=1e-3, hull=False),
    "xtol off": dict(jac="2-point", diff_step=1e-3, hull=True, xtol=None),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--variants", nargs="*", default=None, help="subset of variant names (indices)")
    args_cli = parser.parse_args()

    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    args = Args.from_yaml(args_cli.config, verbose=False, path_out=os.path.expandvars("$SCRATCH/minimizer_lsq/restarts"),
                          out_folder=None)
    with contextlib.redirect_stdout(io.StringIO()):
        analysis = Analysis(args, out_folder=args.out_folder)
    fitter, like = analysis.fitter, analysis.like
    pars = fitter.initial_parameters()
    cube0 = np.asarray(fitter.sampling_point_from_parameters({n: p["value"] for n, p in pars.items()}), float)
    blocks = like.whitening_blocks()
    names = list(like.free_params)
    items = list(VARIANTS.items())
    if args_cli.variants:
        items = [items[int(i)] for i in args_cli.variants]
    for label, v in items:
        stats = {"wall": 0, "calls": 0}

        def fun(x, v=v, stats=stats):
            stats["calls"] += 1
            r = like.whitened_residuals(fitter._values_from_input(x), blocks, apply_hull=v["hull"])
            if r is None:
                stats["wall"] += 1
                return np.full(n_res, 1e3)
            return r

        n_res = len(like.whitened_residuals(fitter._values_from_input(cube0), blocks))
        x = np.clip(cube0, 1e-6, 1 - 1e-6)
        print(f"== {label}: start chi2 {like.get_chi2(fitter._values_from_input(x)):.3f}", flush=True)
        for rnd in range(args_cli.rounds):
            stats.update(wall=0, calls=0)
            sol = least_squares(fun, x, bounds=(0, 1), method="trf", x_scale="jac", jac=v["jac"],
                                diff_step=v["diff_step"], max_nfev=200, ftol=1e-10, xtol=v.get("xtol", 1e-10), gtol=1e-10)
            at_bound = [names[i] for i in np.where((sol.x < 1e-4) | (sol.x > 1 - 1e-4))[0]]
            chi2_hull = like.get_chi2(fitter._values_from_input(sol.x))
            print(f"  round {rnd + 1}: -2lnP {2 * sol.cost:.3f} (chi2 with hull {chi2_hull:.3f}), {sol.nfev} steps, "
                  f"{stats['calls']} calls, {stats['wall']} on the wall, stop: {sol.message} "
                  f"(|grad| {np.max(np.abs(sol.grad)):.2e}, optimality {sol.optimality:.2e}); "
                  f"at bounds: {at_bound or 'none'}", flush=True)
            moved = np.max(np.abs(sol.x - x))
            x = sol.x
            if moved < 1e-8:
                print("  no move: stop", flush=True)
                break
        cube = x
        vals = fitter._values_from_input(cube)
        print(f"  end: {fitter.training_hull_report(cube)}", flush=True)


if __name__ == "__main__":
    main()
