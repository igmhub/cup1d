"""Predict the prior-volume shift of n_star from a best fit, without a chain.

Laplace approximation around a minimizer result, in coordinates where the
model is linear in the contaminant amplitudes A (A = s^2 for `otype: square`):

1. Gauss-Newton Hessian J^T C^-1 J at the best fit (unit-cube coordinates),
   converted to A for the square amplitudes (dA/dx = 2 s (s_max - s_min));
   its inverse is the Gaussian posterior covariance Sigma (no prior).
2. Gradient g of n_star (and Delta2_star) with respect to the cosmological
   cube coordinates, by finite differences.
3. For a Gaussian, the mean of n_star given A is linear:
   n_star = n_true + beta . (A - A_true),  beta = Cov(n, A) Sigma_AA^-1.
   So the shift is beta . (<A> - A_true), where <A> is the mean of
   N(A_true, Sigma_AA) times the prior on A, on A >= 0. The prior only acts on
   A; the other parameters are marginalized analytically by the Gaussian.
4. <A> by sampling the 14-D amplitude posterior (emcee) for three priors:
   flat in A, flat in s (A = s^2), flat in log A (log A >= -10).

The truth can be replaced (`--null`: A_true = 0) keeping the Hessian, which
is valid when the model is linear in A (the Hessian in A does not depend on A).
Prints the shifts, absolute and in units of the posterior sigma under each
prior (conditional variance plus beta Var(A) beta^T).

    python scripts/validation/hcd_boundary/predict_shift.py <minimizer_results.npy> [--null]
"""
import argparse

import emcee
import numpy as np
from lace.cosmo.parameters import COSMOLOGY_PARAMETERS

from cup1d.inference.analysis import Analysis
from cup1d.inference.curvature import difference_step

parser = argparse.ArgumentParser()
parser.add_argument("results")
parser.add_argument("--null", action="store_true", help="truth A = 0, same Hessian")
parser.add_argument("--steps", type=int, default=20000)
parser.add_argument("--hessian_step", type=float, default=1e-4)
parser.add_argument("--scales", type=float, nargs="+", default=[1.0],
                    help="also predict with the true amplitudes times these factors")
parser.add_argument("--priors", nargs="+", default=["flat_A", "flat_s", "log_A"])
cli = parser.parse_args()

fitter = Analysis.from_results(cli.results).fitter
free = fitter.like.free_params
names = list(free)
x0 = np.asarray(fitter.mle_cube, dtype=float)
lo = np.array([free[n]["min_value"] for n in names])
width = np.array([free[n]["max_value"] for n in names]) - lo
amp = np.array([free[n].get("hessian_transform") == "square" for n in names])
iamp = np.flatnonzero(amp)
s0 = lo + x0 * width
print("amplitudes:", [names[i] for i in iamp])

# 1. Hessian (likelihood and Gaussian priors only), to A coordinates
hess = fitter._gauss_newton_hessian(cli.hessian_step)
hess = 0.5 * (hess + hess.T)
dadx = np.ones(len(names))
dadx[amp] = 2 * s0[amp] * width[amp]
if np.any(np.abs(dadx[amp]) < 1e-6):
    raise ValueError("an amplitude is at s = 0: dA/ds = 0, use a fit with A > 0")
hess_a = hess / np.outer(dadx, dadx)
sigma = np.linalg.inv(hess_a)

# 2. gradient of (Delta2_star, n_star) in the cube coordinates
def star(point):
    params = fitter.parameters_from_sampling_point(point)
    return np.asarray(fitter.like.theory.get_star_params_for_parameters(params))[:2]

grad = np.zeros((2, len(names)))
for i, n in enumerate(names):
    if n not in COSMOLOGY_PARAMETERS:
        continue
    h = difference_step(x0[i], cli.hessian_step)
    e = np.zeros(len(names)); e[i] = h
    grad[:, i] = (star(x0 + e) - star(x0 - e)) / (2 * h) if x0[i] - h >= 0 else (star(x0 + e) - star(x0)) / h

# 3. linear response of (Delta2_star, n_star) to the amplitudes
cov_star_a = grad @ sigma[:, iamp]                      # (2, n_amp)
sig_aa = sigma[np.ix_(iamp, iamp)]
prec_aa = np.linalg.inv(sig_aa)
beta = cov_star_a @ prec_aa                             # (2, n_amp)
sig_star = np.sqrt(np.diag(grad @ sigma @ grad.T))
a_true0 = np.zeros(len(iamp)) if cli.null else s0[iamp] ** 2
a_true = a_true0
a_max = (lo[iamp] + width[iamp]) ** 2
print("Gaussian sigma (Delta2_star, n_star):", sig_star)
print(f"{'amplitude':16s} {'A_true':>9s} {'sigma_A':>9s} {'beta_n/sig_n':>12s}")
for k, i in enumerate(iamp):
    print(f"{names[i]:16s} {a_true[k]:9.5f} {np.sqrt(sig_aa[k, k]):9.5f} {beta[1, k] / sig_star[1]:12.2f}")

# 4. mean amplitudes under each prior
def make_logp(prior, a_true):
    def logp(v):
        v = np.atleast_2d(v)
        if prior == "flat_A":
            a = v
            ok = np.all((a >= 0) & (a <= a_max), axis=1)
        elif prior == "flat_s":  # sampled in s = sqrt(A), flat
            a = v**2
            ok = np.all((v >= 0) & (a <= a_max), axis=1)
        else:  # sampled in log A, flat
            a = np.exp(v)
            ok = np.all((v >= -10) & (a <= a_max), axis=1)
        d = a - a_true
        out = -0.5 * np.einsum("ij,jk,ik->i", d, prec_aa, d)
        return np.where(ok, out, -np.inf)
    return logp

rng = np.random.default_rng(1)
nwalk, ndim = 64, len(iamp)
# conditional covariance of (Delta2_star, n_star) given the amplitudes
cond = grad @ sigma @ grad.T - beta @ sig_aa @ beta.T
for scale in cli.scales:
    a_true = scale * a_true0
    print(f"\n--- true amplitudes x {scale}")
    print(f"{'prior':8s} {'d n_star':>9s} {'sig n_star':>10s} {'d n/sig':>8s} {'d Delta2/sig':>12s}   tau_max")
    contributions = {}
    for prior in cli.priors:
        # start: around the truth (inside the bounds)
        a_start = np.clip(a_true + 0.3 * np.sqrt(np.diag(sig_aa)) * np.abs(rng.standard_normal((nwalk, ndim))), 1e-4, None)
        a_start = np.minimum(a_start, 0.9 * a_max)
        start = {"flat_A": a_start, "flat_s": np.sqrt(a_start), "log_A": np.log(a_start)}[prior]
        sampler = emcee.EnsembleSampler(nwalk, ndim, make_logp(prior, a_true), vectorize=True)
        sampler.run_mcmc(start, cli.steps, progress=False)
        chain = sampler.get_chain(discard=cli.steps // 2, flat=True)
        a = {"flat_A": chain, "flat_s": chain**2, "log_A": np.exp(chain)}[prior]
        shift = beta @ (a.mean(axis=0) - a_true)
        # posterior covariance of the star parameters under this prior
        post = cond + beta @ np.cov(a.T) @ beta.T
        sig_post = np.sqrt(np.diag(post))
        tau = np.max(sampler.get_autocorr_time(quiet=True))
        print(f"{prior:8s} {shift[1]:+9.4f} {sig_post[1]:10.4f} {shift[1] / sig_post[1]:+8.2f} "
              f"{shift[0] / sig_post[0]:+12.2f}   {tau:7.0f}")
        contributions[prior] = beta[1] * (a.mean(axis=0) - a_true) / sig_post[1]
    # each amplitude's part of the n_star shift (sigma), sums to the total
    print(f"{'amplitude':16s} {'A_true':>9s} {'A/sig_A':>8s} " + " ".join(f"{p:>8s}" for p in cli.priors))
    for k, i in enumerate(iamp):
        print(f"{names[i]:16s} {a_true[k]:9.5f} {a_true[k] / np.sqrt(sig_aa[k, k]):8.2f} "
              + " ".join(f"{contributions[p][k]:+8.2f}" for p in cli.priors))
