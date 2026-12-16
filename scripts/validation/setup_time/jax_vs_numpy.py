"""JAX chi2 against NumPy chi2 at random admissible points of a configuration.

    python scripts/validation/setup_time/jax_vs_numpy.py config.yaml [...]
"""
import sys

import numpy as np

from cup1d import Analysis, Args


def check(config, n=6):
    import jax

    from cup1d.numerics import get_backend
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

    args = Args.from_yaml(config, verbose=False)
    args.numerical_backend = "numpy"
    analysis = Analysis(args, out_folder="/pscratch/sd/j/jjchaves/setup_profile/jaxcheck", create_output=False)
    fitter = analysis.fitter
    backend = get_backend("jax")
    evaluate, to_physical = build_log_density(prepare_likelihood(analysis.like, backend), backend)
    f = jax.jit(lambda u: evaluate(to_physical(u)))
    rng = np.random.default_rng(1)
    centre = fitter.sampling_point_from_parameters()
    worst, used = 0.0, 0
    for _ in range(40):
        cube = np.clip(centre + 0.05 * rng.standard_normal(fitter.ndim), 0, 1)
        out = f(cube)
        if not bool(out["support"][0]):
            continue
        c_np, c_jax = fitter.get_chi2(cube), float(out["chi2"][0])
        worst = max(worst, abs(c_jax - c_np) / abs(c_np))
        used += 1
        if used == n:
            break
    print(f"{config}: {used} points, chi2 ~{c_np:.2f}, max |JAX-NumPy|/NumPy = {worst:.1e}", flush=True)
    return worst


if __name__ == "__main__":
    bad = [c for c in sys.argv[1:] if check(c) > 1e-9]
    print("FAILED:" if bad else "all equal", *bad)
