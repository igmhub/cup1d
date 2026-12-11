"""T7 follow-up: bounded L-BFGS-B with exact JAX gradients vs least squares.

Runs ``Fitter.run_minimizer`` with ``minimizer.method: lbfgsb`` (JAX backend)
from the matched starts of ``t7_minimizer_benchmark.py`` (stored in its
results file), with and without the Nelder-Mead check, and compares the final
NumPy chi2 and time with the least-squares JAX runs stored there.

    JAX_ENABLE_X64=1 python scripts/validation/jax/t7_lbfgsb_benchmark.py T7.json OUT.json
"""

import json
import os
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

from cup1d import Analysis, Args  # noqa: E402
from cup1d.numerics.minimize import CompiledResiduals  # noqa: E402


def main(t7_path, path):
    t7 = json.load(open(t7_path))
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=tempfile.mkdtemp(), create_output=False)
    fitter = analysis.fitter
    compiled = CompiledResiduals(analysis.like)
    ic = fitter.sampling_point_from_parameters()
    clock = time.perf_counter()
    compiled.cost_and_gradient(ic)
    results = {"compile_and_first_gradient_seconds": time.perf_counter() - clock,
               "cpu_affinity": sorted(os.sched_getaffinity(0)), "runs": {}}
    args.minimizer["method"] = "lbfgsb"
    for check in (False, True):
        args.minimizer["check_nelder_mead"] = check
        for name, start in t7["starts"].items():
            label = f"{name}/lbfgsb" + ("+nm" if check else "")
            print("===", label, flush=True)
            fitter.compiled_residuals = compiled
            compiled.n_value = compiled.n_gradient = 0
            compiled.seconds = 0.0
            clock = time.perf_counter()
            fitter.run_minimizer(p0=np.asarray(start), restart=True)
            seconds = time.perf_counter() - clock
            cube = np.asarray(fitter.mle_cube, dtype=float)
            res = fitter.lbfgsb_result
            fitter.compiled_residuals = None
            reference = t7["runs"][f"{name}/jax"]
            results["runs"][label] = {
                "chi2_numpy": float(fitter.get_chi2(cube)), "seconds_total": seconds,
                "cube": cube.tolist(), "near_bounds_2pct": fitter.near_prior_bounds(cube, fraction=0.02, text=False),
                "hull_report": str(fitter.training_hull_report(cube)),
                "lbfgsb": {"cost_x2": 2 * float(res.fun), "nit": int(res.nit), "ncalls": int(res.ncalls),
                           "nwall": int(res.nwall), "message": str(res.message),
                           "max_projected_gradient": float(np.max(np.abs(
                               np.where((res.x <= 0) & (res.jac > 0) | (res.x >= 1) & (res.jac < 0), 0, res.jac))))},
                "compiled_calls": {"value": compiled.n_value, "gradient": compiled.n_gradient,
                                   "device_seconds": compiled.seconds},
                "least_squares_jax": {"chi2_numpy": reference["chi2_numpy"],
                                      "seconds_total": reference["seconds_total"]},
                "max_cube_shift_vs_least_squares": float(np.max(np.abs(cube - np.asarray(reference["cube"])))),
            }
            print(label, results["runs"][label]["chi2_numpy"], seconds, "lsq:", reference["chi2_numpy"],
                  reference["seconds_total"], flush=True)
            json.dump(results, open(path, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(*sys.argv[1:3])
