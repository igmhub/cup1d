"""Global minimizers on the compiled batch likelihood: CMA-ES, differential evolution, PSO (2026-12-20).

    python global_min.py <config.yaml> --start <minimizer_results.npy> --method cmaes --seed 0 --sigma 0.05 \
        [--popsize 128] [--max-evals 200000] [--out run.json]

The objective is chi2 from CompiledResiduals.evaluate_batch on unit-cube points (JAX, whole populations in one
call, ~0.3 ms per point on a login-node CPU); points outside the training hull or the star priors (support False)
get +inf and simply rank last, so the hull wall needs no special treatment (unlike trust-region least squares,
which stops at the wall, and 50-D Nelder-Mead, which stops while still descending).

Starts: --start gives the centre (its mle_cube); --sigma the initial spread in unit-cube coordinates (0.3 or more
for a broad start). The initial population is drawn around the centre and only admissible points are kept.

Written to check whether the node-scan minimizers (forest_mpg7a, 50 parameters, best fits on the hull edge) find
the minimum: independent seeds and starts must agree to ~0.1 in chi2.
"""

import argparse
import json
import os
import time

os.environ.setdefault("JAX_ENABLE_X64", "1")

import numpy as np

from cup1d.configuration import Args
from cup1d.inference import Analysis


class Objective:
    """Batched chi2 on the unit cube; +inf outside [0, 1], the hull or the star priors."""

    def __init__(self, fitter, key="chi2"):
        import jax.numpy as jnp

        self.jnp = jnp
        self.fitter = fitter
        self.key = key  # "chi2" (with analytic_marg: -2 ln L_marg) or "objective_profile"
        self.n_evals = 0
        self.best = (np.inf, None)
        self.history = []

    def __call__(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        inside = np.all((X >= 0) & (X <= 1), axis=1)
        # always the whole batch (clipped): a fixed shape per call site, so JAX compiles once per batch size
        # (evaluating only the points inside the cube gave a new shape, and a new compilation, at every call
        # until the memory ran out)
        res = self.fitter.compiled_residuals.evaluate_batch(self.jnp.asarray(np.clip(X, 0, 1)))
        chi2 = np.asarray(res[self.key], float)
        ok = np.asarray(res["support"], bool) & np.isfinite(chi2) & inside
        out = np.where(ok, chi2, np.inf)
        self.n_evals += len(X)
        i = int(np.argmin(out))
        if out[i] < self.best[0]:
            self.best = (float(out[i]), X[i].copy())
        self.history.append((self.n_evals, self.best[0]))
        return out


def initial_population(obj, centre, sigma, n, rng, max_tries=50):
    """n admissible points from centre + sigma * N(0, 1), clipped to the cube."""
    pts = []
    for _ in range(max_tries):
        X = np.clip(centre + sigma * rng.standard_normal((4 * n, len(centre))), 0, 1)
        f = obj(X)
        pts.extend(X[np.isfinite(f)])
        if len(pts) >= n:
            return np.array(pts[:n])
    if not pts:
        raise RuntimeError("no admissible point in the initial population")
    return np.array(pts)


def cmaes(obj, centre, sigma, popsize, max_evals, rng, tol=1e-4):
    """Standard (mu/mu_w, lambda)-CMA-ES (Hansen 2016 tutorial defaults), bounds by +inf."""
    n = len(centre)
    lam = popsize
    mu = lam // 2
    w = np.log(mu + 0.5) - np.log(np.arange(1, mu + 1))
    w /= w.sum()
    mueff = 1 / np.sum(w ** 2)
    cc = (4 + mueff / n) / (n + 4 + 2 * mueff / n)
    cs = (mueff + 2) / (n + mueff + 5)
    c1 = 2 / ((n + 1.3) ** 2 + mueff)
    cmu = min(1 - c1, 2 * (mueff - 2 + 1 / mueff) / ((n + 2) ** 2 + mueff))
    damps = 1 + 2 * max(0, np.sqrt((mueff - 1) / (n + 1)) - 1) + cs
    chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n ** 2))
    m = centre.copy()
    pc = np.zeros(n)
    ps = np.zeros(n)
    C = np.eye(n)
    B, D = np.eye(n), np.ones(n)
    gen, stall, last = 0, 0, np.inf
    while obj.n_evals < max_evals:
        # resampling: draw candidates until lam admissible ones (the search distribution truncated to the
        # admissible region: hull, star priors, cube); shrinking sigma instead collapses the search on the hull edge
        Ys, fs = [], []
        for _ in range(20):
            Yc = rng.standard_normal((2 * lam, n)) @ (B * D).T
            fc = obj(m + sigma * Yc)
            ok = np.isfinite(fc)
            Ys.append(Yc[ok])
            fs.append(fc[ok])
            if sum(len(y) for y in Ys) >= lam:
                break
        Y = np.concatenate(Ys)[:lam]
        f = np.concatenate(fs)[:lam]
        if len(f) < mu:  # almost nothing admissible at this scale: step toward the best point and shrink
            m = 0.5 * (m + obj.best[1])
            sigma *= 0.5
            continue
        # elitist injection (Hansen 2011, injecting external solutions): the best point so far replaces the worst
        # candidate, its step clipped in Mahalanobis norm; without it the search can drift off a narrow valley it
        # started in and never return (runs started at a best fit stayed at the start value)
        if obj.best[1] is not None:
            yb = (obj.best[1] - m) / sigma
            nb = np.linalg.norm((B @ np.diag(1 / D) @ B.T) @ yb)
            cap = np.sqrt(n) + 2 * n / (n + 2)
            Y[np.argmax(f)] = yb * min(1.0, cap / max(nb, 1e-300))
            f[np.argmax(f)] = obj.best[0]
        order = np.argsort(f)
        ysel = Y[order[:mu]]
        yw = w @ ysel
        m = m + sigma * yw
        Cinvsqrt = B @ np.diag(1 / D) @ B.T
        ps = (1 - cs) * ps + np.sqrt(cs * (2 - cs) * mueff) * (Cinvsqrt @ yw)
        hsig = np.linalg.norm(ps) / np.sqrt(1 - (1 - cs) ** (2 * (gen + 1))) / chin < 1.4 + 2 / (n + 1)
        pc = (1 - cc) * pc + hsig * np.sqrt(cc * (2 - cc) * mueff) * yw
        C = ((1 - c1 - cmu) * C + c1 * (np.outer(pc, pc) + (1 - hsig) * cc * (2 - cc) * C)
             + cmu * (ysel.T * w) @ ysel)
        sigma *= np.exp((cs / damps) * (np.linalg.norm(ps) / chin - 1))
        C = 0.5 * (C + C.T)
        evals, B = np.linalg.eigh(C)
        D = np.sqrt(np.maximum(evals, 1e-20))
        gen += 1
        fbest = obj.best[0]
        stall = stall + 1 if last - fbest < tol else 0
        last = min(last, fbest)
        if gen % 20 == 0:
            print(f"  gen {gen:4d} evals {obj.n_evals:7d} best {fbest:.4f} sigma {sigma:.2e}", flush=True)
        if stall >= 300 or sigma * D.max() < 1e-6:
            break
    return obj.best


def de(obj, centre, sigma, popsize, max_evals, rng):
    from scipy.optimize import differential_evolution

    n = len(centre)
    init = initial_population(obj, centre, sigma, popsize, rng)
    res = differential_evolution(lambda X: obj(X.T), bounds=[(0, 1)] * n, init=init, vectorized=True,
                                 maxiter=max(1, max_evals // popsize), tol=0, atol=1e-4, polish=False,
                                 updating="deferred", seed=int(rng.integers(1 << 31)), mutation=(0.5, 1.0),
                                 recombination=0.9)
    return obj.best


def pso(obj, centre, sigma, popsize, max_evals, rng):
    import pyswarms as ps

    n = len(centre)
    init = initial_population(obj, centre, sigma, popsize, rng)
    opt = ps.single.GlobalBestPSO(n_particles=len(init), dimensions=n, options={"c1": 1.5, "c2": 1.5, "w": 0.7},
                                  bounds=(np.zeros(n), np.ones(n)), init_pos=init)
    opt.optimize(lambda X: obj(X), iters=max(1, max_evals // len(init)), verbose=False)
    return obj.best


METHODS = {"cmaes": cmaes, "de": de, "pso": pso}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--start", default=None, help="minimizer_results.npy whose mle_cube is the centre")
    ap.add_argument("--start-ic", default=None,
                    help="IC file (save_ic.py / --save-ic): its histories interpolated onto this model's nodes are the centre")
    ap.add_argument("--save-ic", default=None, help="write the best fit as an IC file (Analysis.save_global_ic)")
    ap.add_argument("--method", choices=METHODS, default="cmaes")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.05)
    ap.add_argument("--popsize", type=int, default=128)
    ap.add_argument("--max-evals", type=int, default=200000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--objective", default="chi2", choices=("chi2", "objective_profile"),
                    help="with analytic_marg: chi2 = -2 ln of the marginal likelihood; objective_profile = chi2 "
                         "minimized over the marginalized coefficients (+ their Gaussian prior)")
    a = ap.parse_args()
    args = Args.from_yaml(a.config, verbose=False)
    an = Analysis(args, out_folder=args.out_folder)
    obj = Objective(an.fitter, key=a.objective)
    if a.start_ic:
        an.fitter.like.set_ic_global(a.start_ic, verbose=False)
        pars = an.fitter.initial_parameters()
        names = list(an.fitter.like.free_param_names)
        centre = np.clip([an.fitter.value_in_cube(n, pars[n]["value"]) for n in names], 0, 1)
        if not np.isfinite(obj(np.asarray(centre)[None])[0]):
            centre = an.fitter.admissible_start(np.asarray(centre))
        centre = np.asarray(centre, float)
    else:
        centre = np.asarray(np.load(a.start, allow_pickle=True).item()["fit"]["mle_cube"], float)
    print(f"start chi2 {obj(centre[None])[0]:.4f}", flush=True)
    rng = np.random.default_rng(a.seed)
    t = time.time()
    fbest, xbest = METHODS[a.method](obj, centre, a.sigma, a.popsize, a.max_evals, rng)
    print(f"{a.method} seed {a.seed} sigma {a.sigma}: chi2 {fbest:.4f} after {obj.n_evals} evaluations, "
          f"{time.time() - t:.0f} s", flush=True)
    star = {}
    for label, x, c in (("start", centre, None), ("best", xbest, fbest)):
        an.fitter.set_mle(x, c if c is not None else float(obj(x[None])[0]), force=True)
        star[label] = {k: float(an.fitter.mle_cosmo[k]) for k in ("Delta2_star", "n_star")}
    print(f"Delta2_star (blinded) start {star['start']['Delta2_star']:.4f} -> best {star['best']['Delta2_star']:.4f}; "
          f"n_star start {star['start']['n_star']:.4f} -> best {star['best']['n_star']:.4f}", flush=True)
    if a.save_ic:  # set_mle above left the best fit as the MLE
        an.save_global_ic(a.save_ic)
    if a.out:
        extra = {}
        if getattr(an.fitter.like, "marg_names", None):
            res = an.fitter.compiled_residuals.evaluate_batch(obj.jnp.asarray(np.asarray(xbest)[None]))
            extra = {"chi2_profile": float(res["chi2_profile"][0]), "marginal": float(res["chi2"][0]),
                     "objective_profile": float(res["objective_profile"][0]),
                     "marg_names": list(an.fitter.like.marg_names), "marg_best": np.asarray(res["marg_best"][0]).tolist()}
            print(f"analytic marg: marginal {extra['marginal']:.4f}, profile objective {extra['objective_profile']:.4f}, "
                  f"data chi2 at the conditional best fit {extra['chi2_profile']:.4f}")
        json.dump({**extra, "method": a.method, "seed": a.seed, "sigma": a.sigma, "chi2": fbest, "star": star,
                   "start": a.start or a.start_ic, "n_free": len(xbest), "x": list(map(float, xbest)),
                   "names": list(an.fitter.like.free_param_names), "n_evals": obj.n_evals,
                   "history": obj.history[::10]}, open(a.out, "w"))
