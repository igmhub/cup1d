"""T7: baseline minimizer with finite-difference (NumPy) vs automatic (JAX) Jacobians.

Runs ``Fitter.run_minimizer`` (least squares, then the Nelder-Mead check) from
matched starts with each backend and records objective values, solver
diagnostics, active boundaries, evaluation counts and timings.

    JAX_ENABLE_X64=1 python scripts/validation/jax/t7_minimizer_benchmark.py OUT.json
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
from cup1d.numerics.minimize import CompiledResiduals, gauss_newton_hessian  # noqa: E402


def run(analysis, start, compiled):
    fitter = analysis.fitter
    fitter.compiled_residuals = compiled
    if compiled is not None:
        compiled.n_value = compiled.n_jacobian = 0
        compiled.seconds = 0.0
    clock = time.perf_counter()
    fitter.run_minimizer(p0=start.copy(), restart=True)
    seconds = time.perf_counter() - clock
    cube = np.asarray(fitter.mle_cube, dtype=float)
    lsq = getattr(fitter, "lsq_result", None)
    fitter.compiled_residuals = None
    chi2 = float(fitter.get_chi2(cube))  # always the NumPy likelihood
    log_post = float(fitter.log_prob(cube))
    hull = fitter.training_hull_report(cube)
    out = {
        "chi2_numpy": chi2, "log_posterior_numpy": log_post, "cube": cube.tolist(),
        "in_bounds": bool(np.all((cube >= 0) & (cube <= 1))),
        "near_bounds_2pct": fitter.near_prior_bounds(cube, fraction=0.02, text=False),
        "hull_report": str(hull), "seconds_total": seconds,
        "lsq": None if lsq is None else {
            "cost_x2": 2 * float(lsq.cost), "nfev": int(lsq.nfev), "njev": int(lsq.njev or 0),
            "ncalls": int(lsq.ncalls), "status": int(lsq.status), "message": str(lsq.message),
            "optimality": float(lsq.optimality), "active_mask_nonzero": int(np.count_nonzero(lsq.active_mask)),
        },
    }
    if compiled is not None:
        out["compiled_calls"] = {"value": compiled.n_value, "value_and_jacobian": compiled.n_jacobian,
                                 "device_seconds": compiled.seconds}
    return out


def main(path):
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=tempfile.mkdtemp(), create_output=False)
    fitter = analysis.fitter
    rng = np.random.default_rng(2026)
    ic = fitter.sampling_point_from_parameters()
    starts = {"ic": ic}
    for k in range(2):
        starts[f"perturbed_{k}"] = np.clip(ic + rng.normal(scale=0.03, size=len(ic)), 0.02, 0.98)
    clock = time.perf_counter()
    compiled = CompiledResiduals(analysis.like)
    compiled.residuals(ic)
    compiled.jacobian(ic)
    setup = time.perf_counter() - clock
    results = {"compile_and_first_jacobian_seconds": setup, "starts": {k: v.tolist() for k, v in starts.items()},
               "cpu_affinity": sorted(os.sched_getaffinity(0)), "runs": {}}
    for name, start in starts.items():
        for backend in ("jax", "numpy"):
            print(f"=== {name} {backend}", flush=True)
            results["runs"][f"{name}/{backend}"] = run(analysis, start, compiled if backend == "jax" else None)
            json.dump(results, open(path, "w"), indent=1)
    # Gauss-Newton errors at the JAX best fit of the IC start
    fitter.mle_cube = np.asarray(results["runs"]["ic/jax"]["cube"])
    fitter.compiled_residuals = None
    fd = fitter._gauss_newton_hessian(1e-4)
    blocks = gauss_newton_hessian(fitter, compiled)
    joint = gauss_newton_hessian(fitter, compiled, joint=True)
    err = lambda h: np.sqrt(np.diag(np.linalg.inv(h + 12.0 * np.eye(len(h)))))
    results["gauss_newton_errors"] = {"names": list(analysis.like.free_params),
                                      "finite_difference_blocks": err(fd).tolist(),
                                      "jax_blocks": err(blocks).tolist(), "jax_joint": err(joint).tolist()}
    json.dump(results, open(path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
