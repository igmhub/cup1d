"""Second minimizer start of arinyo_direct on real data, from the forest_mpg best fit.

The start is the forest_mpg_gp best fit projected onto the arinyo_direct model:
As, ns, contaminants and systematics of the forest best fit, and the Arinyo
histories fitted (least squares, sampled space) to the GP's Arinyo coefficients
at that point. The fit then runs as the configured minimizer (JAX backend) with
errors from the exact JAX Hessian. Tests whether the direct fit on data has
several minima (the noiseless emulator forecast had).

Writes ``second_start_<config stem>.json`` (best-fit unit-cube point, chi2,
Hessian covariance in the unit cube): no unblinded number is stored or printed.

Usage (login node, CPU)::

    JAX_PLATFORMS=cpu python scripts/validation/arinyo_direct/second_start.py \\
        --config configs/hires/variations/arinyo_direct.yaml \\
        --forest_results $OUT/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_3/minimizer_results.npy
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from synthetic_validation import fit_histories_to  # noqa: E402

from cup1d import Analysis, Args  # noqa: E402


def run(config, forest_results, out_dir, log=print):
    args = Args.from_yaml(config, verbose=False)
    args.numerical_backend = "numpy"
    analysis = Analysis(args, create_output=False)
    like, fitter = analysis.like, analysis.fitter
    names = list(like.free_params)
    z = np.asarray(like._union_emulator_grid()[0], dtype=float)
    forest = Analysis.from_results(forest_results)
    f_point = forest.fitter.parameters_from_sampling_point(forest.fitter.mle_cube)
    call = forest.like.theory.get_emulator_calls(z, like_params=f_point, return_dkms_diMpc=False)
    gp = {k: np.asarray(v, dtype=float) for k, v in forest.like.theory.emulator.arinyo(call).items()}
    forest_chi2 = float(forest.fitter.mle_chi2)
    del forest
    start = {n: f_point[n] if n in f_point else like.free_params[n]["value"] for n in names}
    start.update(fit_histories_to(like.theory.model_igm.models["A_model"], z, gp, names))
    fitter.set_numerical_backend("jax")
    if fitter.numerical_backend != "jax":
        raise RuntimeError("JAX backend needed for the exact Hessian")
    cube = np.asarray(fitter.point_to_unit_cube(start), dtype=float)
    outside = [n for n, c in zip(names, cube) if not 0 <= c <= 1]
    cube = np.clip(cube, 1e-3, 1 - 1e-3)
    chi2_start = float(fitter.get_chi2(cube))
    log(f"start chi2 {chi2_start:.2f} (outside the priors, clipped: {outside})")
    t0 = time.time()
    fitter.run_minimizer(p0=cube)
    minutes = (time.time() - t0) / 60
    fitter.estimate_mle_errors(method="exact")
    result = {
        "config": str(config), "forest_results": str(forest_results), "forest_chi2": forest_chi2,
        "names": names, "chi2_start": chi2_start, "outside_priors": outside,
        "chi2_fit": float(fitter.mle_chi2), "minutes": minutes,
        "mle_cube": np.asarray(fitter.mle_cube, dtype=float).tolist(),
        "covariance_cube": np.asarray(fitter.mle_covariance_cube, dtype=float).tolist(),
        "sigma_Delta2_star": float(fitter.mle_cosmo_errors["Delta2_star"]),
        "sigma_n_star": float(fitter.mle_cosmo_errors["n_star"]),
        "rho_star": float(fitter.mle_cosmo_correlation[0, 1]),
        "hessian_rank": int(fitter.mle_hessian_rank),
    }
    out = Path(out_dir) / f"second_start_{Path(config).stem}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))
    log(f"chi2 {chi2_start:.2f} -> {result['chi2_fit']:.2f} ({minutes:.1f} min; forest_mpg {forest_chi2:.2f}); wrote {out}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/hires/variations/arinyo_direct.yaml")
    parser.add_argument("--forest_results", required=True)
    parser.add_argument("--out", default=os.path.join(os.environ.get("SCRATCH", "."), "arinyo_direct", "phase4"))
    arguments = parser.parse_args()
    run(arguments.config, arguments.forest_results, arguments.out)


if __name__ == "__main__":
    main()
