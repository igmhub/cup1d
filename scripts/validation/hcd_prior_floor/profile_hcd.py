"""Profile chi2 of one HCD amplitude: fix u = ln(A + A0) on a grid, re-minimize all the other parameters
(JAX least squares), and record chi2 and the star parameters. Each grid point starts from the neighbouring grid
point's minimum and from the lowest-chi2 chain samples near that u (u reset to the grid value), keeping the lowest
result: a warm start alone stays stuck against the training-hull walls (2026-12-17: +39 at u = -4.4, while chain
samples there were at +22).

Star parameters are kept blinded: only their shifts from the best fit are computed, added to the blinded best fit.

    python profile_hcd.py <fit_folder> [parameter] [n_grid] [out.npz] [seed_chain_folder]

fit_folder holds minimizer_results.npy (and emcee_chain.h5 unless seed_chain_folder is given). Seeds from another
chain (e.g. two HCD nodes for a one-node fit) are matched by parameter name, unit-cube coordinates (same bounds).
"""
import sys

import numpy as np

from cup1d import Analysis
from cup1d.inference.minimize import least_squares_minimize


def main():
    folder = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "HCD_damp1_0"
    n_grid = int(sys.argv[3]) if len(sys.argv) > 3 else 10
    out = sys.argv[4] if len(sys.argv) > 4 else f"{folder}/profile_{name}.npz"
    seed_folder = sys.argv[5] if len(sys.argv) > 5 else folder

    analysis = Analysis.from_results(folder + "/minimizer_results.npy")
    fitter = analysis.fitter
    compiled = fitter.compiled_residuals
    names = list(fitter.like.free_param_names)
    k = names.index(name)
    low, high = fitter.like.free_params[name]["min_value"], fitter.like.free_params[name]["max_value"]
    others = np.array([i for i in range(fitter.ndim) if i != k])
    best_cube = np.asarray(fitter.mle_cube, float)
    chi2_best = fitter.get_chi2(best_cube)

    def star(cube):
        return np.asarray(fitter.like.theory.get_star_params_for_parameters(
            fitter.parameters_from_sampling_point(cube)))[:2]

    star_best = star(best_cube)
    blinded_best = np.array([fitter.mle_cosmo["Delta2_star"], fitter.mle_cosmo["n_star"]])
    u_best = low + best_cube[k] * (high - low)
    print(f"best fit: chi2 {chi2_best:.2f}, u = {u_best:.2f}; blinded star {blinded_best.round(4)}")

    # chain samples (unit cube) and their chi2, after the burn-in of the stored chain
    import emcee

    reader = emcee.backends.HDFBackend(seed_folder + "/emcee_chain.h5", read_only=True)
    n_steps = reader.iteration
    chain_cube = reader.get_chain(discard=n_steps // 2, thin=20, flat=True)
    chain_chi2 = -2 * reader.get_log_prob(discard=n_steps // 2, thin=20, flat=True)
    if seed_folder != folder:
        seed_names = list(Analysis.from_results(seed_folder + "/minimizer_results.npy").fitter.like.free_param_names)
        mapped = np.repeat(best_cube[None], len(chain_cube), axis=0)
        for i, n in enumerate(names):
            if n in seed_names:
                mapped[:, i] = chain_cube[:, seed_names.index(n)]
        chain_cube = mapped
        chain_chi2 = np.array([fitter.get_chi2(c) for c in chain_cube[::50]])  # rank seeds in this model
        chain_cube = chain_cube[::50]
    chain_u = low + chain_cube[:, k] * (high - low)

    def minimize_from(start):
        base = start.copy()
        res = least_squares_minimize(lambda x: compiled.residuals(x, base=base, index=others),
                                     start[others], len(compiled.residuals(start[others], base=base, index=others)),
                                     max_nfev=300, log=lambda *a: None,
                                     jac=lambda x: compiled.jacobian(x, base=base, index=others))
        trial = base.copy()
        trial[others] = res.x
        return min((trial, start), key=fitter.get_chi2)

    # two sweeps from the best fit outwards
    grid = np.linspace(low + 0.01, high - 0.01, n_grid)
    step = grid[1] - grid[0]
    rows = {}
    for sweep in (grid[grid <= u_best][::-1], grid[grid > u_best]):
        cube = best_cube.copy()
        for u in sweep:
            starts = [cube.copy()]
            near = np.flatnonzero(np.abs(chain_u - u) < step)
            for i in near[np.argsort(chain_chi2[near])[:4]]:
                starts.append(chain_cube[i].copy())
            results = []
            for start in starts:
                start[k] = (u - low) / (high - low)
                results.append(minimize_from(start))
            cube = min(results, key=fitter.get_chi2)
            chi2 = fitter.get_chi2(cube)
            shift = star(cube) - star_best
            rows[u] = (chi2 - chi2_best, *(blinded_best + shift), *shift)
            print(f"u {u:6.2f}: Delta chi2 {chi2 - chi2_best:+8.3f}  shift Delta2_star {shift[0]:+.4f}  n_star {shift[1]:+.4f}",
                  flush=True)
    u = np.array(sorted(rows))
    table = np.array([rows[x] for x in u])
    np.savez(out, u=u, delta_chi2=table[:, 0], Delta2_star=table[:, 1], n_star=table[:, 2],
             shift_Delta2_star=table[:, 3], shift_n_star=table[:, 4], u_best=u_best, chi2_best=chi2_best,
             blinded_best=blinded_best)
    print("wrote", out)


if __name__ == "__main__":
    main()
