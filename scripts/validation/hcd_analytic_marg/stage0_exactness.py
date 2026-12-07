"""Stage 0: exactness of the analytic HCD marginalization at fixed parameters.

Builds two likelihoods from the configs in this folder: the linear-HCD one
(amplitudes sampled) and the analytically marginalized one. At points taken
from an existing chain (all parameters except the HCD amplitudes), it checks

1. linearity: chi2(a) + a S^-1 a - [same at a_hat] == (a - a_hat) F (a - a_hat)
   for random amplitudes a (the model is affine in a);
2. the conditional best fit: a numerical minimization of chi2(a) + a S^-1 a
   with the linear likelihood reaches a_hat and the same minimum;
3. the marginal likelihood: -2 ln L_marg == chi2(a_hat) + a_hat S^-1 a_hat + ln det F;
4. the predictions of the marginalized likelihood (at a_hat) equal those of the
   linear likelihood with a = a_hat;

and reports P(a_j < 0) of the conditional Gaussian (positivity).

Usage (from the cup1d repository; a compute node is preferred)::

    python scripts/validation/hcd_analytic_marg/stage0_exactness.py \
        --chain <chain_N folder with chain.npy and sampler_results.npy> \
        --n_points 10 --n_minimize 3
"""

import argparse
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm

from cup1d.configuration import Args
from cup1d.inference import Analysis

HERE = Path(__file__).resolve().parent


def build(config, out):
    args = Args.from_yaml(HERE / config, verbose=False, path_out=out, out_folder=None)
    args.file_ic = None
    return Analysis(args, out_folder=str(Path(out) / Path(config).stem)).like


def chain_points(folder, n_points, seed):
    """Physical parameter dicts of random samples (and the best sample) of a chain."""
    result = np.load(Path(folder) / "sampler_results.npy", allow_pickle=True).item()
    names = list(result["parameter_names"])
    bounds = result["parameter_bounds"]
    chain = np.load(Path(folder) / "chain.npy").reshape(-1, len(names))
    lnprob = np.load(Path(folder) / "lnprob.npy").reshape(-1)
    rng = np.random.default_rng(seed)
    rows = [int(np.argmax(lnprob))] + list(rng.choice(len(chain), n_points - 1, replace=False))
    points = []
    for index in rows:
        point = {}
        for j, name in enumerate(names):
            low, high = bounds[name]
            point[name] = low + chain[index, j] * (high - low)
        points.append(point)
    return points


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--chain", required=True, help="chain_N folder of a DR1+hires run")
    parser.add_argument("--n_points", type=int, default=10)
    parser.add_argument("--n_minimize", type=int, default=3,
                        help="points also checked with a numerical minimization")
    parser.add_argument("--n_random", type=int, default=3, help="random amplitudes per point")
    parser.add_argument("--out", default=str(Path.cwd() / "hcd_marg_stage0"),
                        help="scratch output folder of the two analyses")
    parser.add_argument("--seed", type=int, default=0)
    opts = parser.parse_args()

    lin = build("hires_ff_hcd_linear.yaml", opts.out)
    marg = build("hires_ff_hcd_marg.yaml", opts.out)
    names = marg.marg_names
    S_inv = np.diag(1.0 / marg.marg_sigma**2)
    assert set(names) <= set(lin.free_params), "linear config lacks the HCD amplitudes"
    print(f"marginalized: {names}")
    print(f"free parameters: linear {len(lin.free_params)}, marginalized {len(marg.free_params)}")

    rng = np.random.default_rng(opts.seed)
    worst = dict(linearity=0.0, minimum=0.0, a_hat=0.0, marginal=0.0, prediction=0.0)
    negative = []
    for ip, point in enumerate(chain_points(opts.chain, opts.n_points, opts.seed)):
        others = {k: v for k, v in point.items() if k in marg.free_params}
        t0 = time.time()
        cond = marg.marginalized_coefficients(others)
        if cond is None:
            print(f"point {ip}: rejected (hull or priors), skipped")
            continue
        a_hat, cov, F = cond["mean"], cond["cov"], cond["F"]

        def penalized(a):
            values = others | dict(zip(names, a))
            return lin.get_chi2(values) + a @ S_inv @ a

        ref = penalized(a_hat)
        # 1. linearity
        for _ in range(opts.n_random):
            a = rng.multivariate_normal(a_hat, cov)
            expected = (a - a_hat) @ F @ (a - a_hat)
            worst["linearity"] = max(worst["linearity"], abs(penalized(a) - ref - expected))
        # 3. marginal likelihood
        log_marg = marg.get_log_like(others, ignore_log_det_cov=True)[0]
        _, logdet = np.linalg.slogdet(F)
        worst["marginal"] = max(worst["marginal"], abs(-2 * log_marg - (ref + logdet)))
        # 4. predictions
        p_marg = marg.get_p1d_kms(others)[0]
        p_lin = lin.get_p1d_kms(others | dict(zip(names, a_hat)))[0]
        for key in p_marg:
            for row_m, row_l in zip(p_marg[key], p_lin[key]):
                rel = np.max(np.abs(row_m / row_l - 1))
                worst["prediction"] = max(worst["prediction"], rel)
        # 2. numerical minimization
        if ip < opts.n_minimize:
            start = np.array([lin.free_params[n]["value"] for n in names])
            res = minimize(penalized, start, method="L-BFGS-B",
                           options=dict(maxiter=2000, ftol=1e-14, gtol=1e-10))
            worst["minimum"] = max(worst["minimum"], res.fun - ref)
            sig = np.sqrt(np.diag(cov))
            worst["a_hat"] = max(worst["a_hat"], np.max(np.abs(res.x - a_hat) / sig))
        prob_neg = norm.cdf(-a_hat / np.sqrt(np.diag(cov)))
        negative.append(prob_neg)
        print(f"point {ip}: a_hat = {np.round(a_hat, 4)}, sigma = "
              f"{np.round(np.sqrt(np.diag(cov)), 4)}, P(a<0) = {np.round(prob_neg, 3)} "
              f"({time.time() - t0:.1f} s)", flush=True)

    print("\nworst deviations (should be ~0):")
    print(f"  linearity |dchi2|            {worst['linearity']:.2e}")
    print(f"  marginal |d(-2lnL)|          {worst['marginal']:.2e}")
    print(f"  predictions max |rel diff|   {worst['prediction']:.2e}")
    print(f"  minimizer chi2_num - chi2_hat {worst['minimum']:.2e} (>= 0 up to tolerance)")
    print(f"  minimizer |a_num - a_hat|/sigma {worst['a_hat']:.2e}")
    if negative:
        negative = np.array(negative)
        print("mean P(a<0) per coefficient:")
        for name, value in zip(names, negative.mean(axis=0)):
            print(f"  {name}: {value:.3f}")


if __name__ == "__main__":
    main()
