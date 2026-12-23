"""Best fit inside the training hull with an interior-point Newton method, from several starts.

    python scripts/validation/pressure_recovery/interior_minimum.py CONFIG_NAME [--starts 6] [--no-save]

Why: at a best fit on the hull, L-BFGS-B, least squares and Nelder-Mead stop at the wall, tens above the minimum
(docs/problems.md #29). Here -2 ln P gets a smooth wall, ``- mu * sum(ln s)`` with ``s`` the distance to every face of
the hull and of the prior box; the minimum for mu = 1, 0.1, 0.01, 0.001 is found with exact Hessians, each from the
previous one, and tends to the constrained minimum. The spread over the starts says whether it is unique.

Saves minimizer_results.npy in a new chain_N folder (the start of the chain) and interior.json (all the starts).
"""
import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax
import jax.numpy as jnp
import numpy as np

from cup1d.configuration import Args
from cup1d.inference import Analysis
from cup1d.numerics.likelihood import build_log_density

HERE = Path(__file__).resolve().parent
MU = (1.0, 0.1, 0.01, 0.001)
STEPS = 0.5 ** np.arange(0, 24)


class Barrier:
    def __init__(self, compiled):
        prepared = compiled.prepared
        evaluate, to_physical = build_log_density(prepared, compiled.backend)

        def parts(cube):
            out = evaluate(to_physical(cube))
            points = jnp.stack([out["emulator_inputs"][name][0] for name in prepared.hull_params], axis=-1)
            # distance to each face; its scale only adds a constant to the logarithm
            slack = -(points @ prepared.hull_matrix.T + prepared.hull_offset) / jnp.abs(prepared.hull_offset)
            return -2 * (out["log_like"][0] + out["log_prior"][0]), slack, out["support"][0]

        def objective(cube, mu):
            value, slack, _ = parts(cube)
            return value - mu * (jnp.log(slack).sum() / len(prepared.hull_params) + jnp.log(cube).sum()
                                 + jnp.log(1 - cube).sum())

        def line(cube, step, sizes, mu):
            def one(size):
                x = cube + size * step
                value, slack, support = parts(x)
                ok = support & jnp.all(slack > 0) & jnp.all((x > 0) & (x < 1))
                return jnp.where(ok, objective(jnp.where(ok, x, cube), mu), jnp.inf)
            return jax.lax.map(one, sizes, batch_size=8)

        self.parts = jax.jit(parts)
        self.value_grad = jax.jit(jax.value_and_grad(objective))
        self.hessian = jax.jit(jax.hessian(objective))
        self.line = jax.jit(line)

    def minimize(self, cube, tol=1e-3, max_iterations=60, mus=MU, edge=1e-4):
        cube = np.clip(cube, edge, 1 - edge)
        iterations = 0
        for mu in mus:
            for _ in range(max_iterations):
                value, grad = self.value_grad(cube, mu)
                w, v = np.linalg.eigh(np.asarray(self.hessian(cube, mu)))
                w = np.maximum(np.abs(w), 1e-6 * np.abs(w).max())  # a descent step also where it is not convex
                step = -v @ ((v.T @ np.asarray(grad)) / w)
                trial = np.asarray(self.line(cube, step, STEPS, mu))
                best = int(np.nanargmin(trial))
                gain = float(value) - trial[best]
                iterations += 1
                if not gain > 0:
                    break
                cube = cube + STEPS[best] * step
                if gain < tol:
                    break
        return np.asarray(cube), float(self.parts(cube)[0]), iterations


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name")
    parser.add_argument("--starts", type=int, default=6)
    parser.add_argument("--no-save", action="store_true")
    a = parser.parse_args()
    args = Args.from_yaml(HERE / "configs" / f"{a.name}.yaml", verbose=False,
                          path_out=os.path.join(os.environ["SCRATCH"], "out_DESI_DR1"))
    analysis = Analysis(args, out_folder=args.out_folder, create_output=not a.no_save)
    fitter = analysis.fitter
    barrier = Barrier(fitter.compiled_residuals)
    pars = fitter.initial_parameters()
    names = list(fitter.like.free_param_names)
    first = np.clip([fitter.value_in_cube(n, pars[n]["value"]) for n in names], 0.01, 0.99)
    first = np.asarray(fitter.admissible_start(first), float)
    rng = np.random.default_rng(0)
    starts = [first]
    while len(starts) < a.starts:  # random points of the prior box pulled towards the first start until admissible
        point, fraction = rng.uniform(0.02, 0.98, len(first)), 1.0
        while not bool(inside(barrier, first + fraction * (point - first))):
            fraction *= 0.8
        starts.append(first + fraction * (point - first))
    runs = []
    for i, start in enumerate(starts):
        t = time.time()
        cube, value, iterations = barrier.minimize(start)
        fitter.set_mle(cube, value, force=True)
        star = fitter.best_fit_star()  # keeps the blinding of real data
        runs.append({"value": value, "cube": cube.tolist(), "Delta2_star": float(star["Delta2_star"]),
                     "n_star": float(star["n_star"]), "min_slack": float(np.min(barrier.parts(cube)[1]))})
        print(f"start {i}: -2 ln P {float(barrier.parts(start)[0]):.1f} -> {value:.3f}, Delta2_star "
              f"{runs[-1]['Delta2_star']:.4f} n_star {runs[-1]['n_star']:.4f}, nearest hull face "
              f"{runs[-1]['min_slack']:.1e}, {iterations} iterations, {time.time() - t:.0f} s", flush=True)
    best = min(runs, key=lambda run: run["value"])
    cube = np.asarray(best["cube"])
    fitter.set_mle(cube, best["value"], force=True)
    out = fitter.compiled_residuals.evaluate_batch(cube[None])
    print(f"{a.name}: best {best['value']:.3f}, data chi2 {float(np.asarray(out['chi2_profile'])[0]):.2f}, starts within "
          f"0.1 of it: {sum(run['value'] < best['value'] + 0.1 for run in runs)}/{len(runs)}")
    print("near a prior edge:", fitter.near_prior_bounds(cube, text=True))
    if a.no_save:
        return
    analysis._save_fit()
    try:
        fitter.estimate_mle_errors()
        analysis._save_fit()
    except ValueError as error:
        print(f"no errors: {error}")
    folder = Path(fitter.save_directory)
    (folder / "interior.json").write_text(json.dumps({"names": names, "runs": runs}))
    print("results in", folder)


def inside(barrier, cube):
    _, slack, support = barrier.parts(cube)
    return bool(support) and bool(np.all(np.asarray(slack) > 0))


if __name__ == "__main__":
    main()
