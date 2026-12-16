"""Bounded Nelder--Mead minimization with restarts, shared by cup1d and lya_interface."""

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


# numerical settings of the inference algorithms used when the configuration
# does not set them (YAML ``minimizer``, ``errors``, ``mcmc.init_scale``,
# ``mcmc.init_rms``; Args resolves them from the CM2026 defaults)
INFERENCE_DEFAULTS = {
    "minimizer": {"neval": 1000, "chi2_tol": 0.1, "xatol": 1e-6, "max_restarts": None,
                  "n_bisect": 20,
                  # "least_squares" (trust region on the whitened residuals, then the Nelder-Mead
                  # check below), "lbfgsb" (JAX backend only: bounded L-BFGS-B with exact
                  # gradients, then the same check) or "nelder_mead"
                  "method": "least_squares", "lsq_max_nfev": 200, "lsq_diff_step": 1e-3,
                  "lbfgsb_maxiter": 2000,
                  "check_nelder_mead": True},
    "errors": {"method": "gauss_newton", "step": 1e-4, "flat_prior_curvature": True},
    "mcmc": {"init_scale": 1.0, "init_rms": 0.01, "init_max_sigma": 0.05, "init_region_prob": 0.68, "converged_steps_over_tau": 50,
             "convergence_check_every": 10000, "convergence_tau_rtol": 0.05,
             "adaptive_burn_in": True, "burn_in_chunk": 250, "burn_in_nsigma": 3.0,
             # adaptive burn-in (decided at the end): at least this many autocorrelation
             # times of the second half of the chain
             "burn_in_min_tau": 1.5,
             "convergence_first_check": 10000, "adaptive_thin": True,
             # adaptive thinning keeps about this many steps per walker in chain.npy
             # (1500 x 512 walkers: ~0.8 GB with derived.npz)
             "stored_steps_per_walker": 1500,
             # total walkers of a new chain, CPU and GPU (0: n_walkers x ndim)
             "n_walkers_total": 512,
             # total walkers of a new chain with the JAX backend on a GPU (0: n_walkers x ndim)
             "n_walkers_gpu": 0,
             # print the emcee progress (step, ms/step) every this many steps (0: never)
             "progress_every": 5000,
             # write the stored chain to emcee_chain.h5 every this many steps (emcee: every step)
             "h5_flush_every": 5000,
             # emcee proposal: "stretch" (emcee default) or "de" (differential
             # evolution, emcee DEMove; never DESnookerMove, which is biased)
             "moves": "de"},
    "nuts": {"num_warmup": 1000, "num_samples": 1000, "num_chains": 4, "seed": 0,
             "target_accept_prob": 0.8, "max_tree_depth": 10, "dense_mass": True,
             "chain_method": "parallel"},
}


def inference_setting(args, section, name):
    """A numerical setting of the inference from the configuration.

    Parameters
    ----------
    args : cup1d.configuration.args.Args or None
        Resolved configuration.
    section : {"minimizer", "errors", "mcmc", "nuts"}
        YAML section.
    name : str
        Key of the section.

    Returns
    -------
    object
        ``args.<section>[name]``, or :data:`INFERENCE_DEFAULTS` without it.
    """
    values = getattr(args, section, None) or {}
    return values.get(name, INFERENCE_DEFAULTS[section][name])


@dataclass(frozen=True)
class RestartResult:
    """Outcome of :func:`nelder_mead_restarts`."""

    x: np.ndarray
    """Best point found, in the unit cube."""
    fun: float
    """Objective at ``x`` (minus the log posterior)."""
    evaluations: int
    """Objective evaluations over all restarts."""
    restarts: int
    """Nelder--Mead runs."""
    success: bool
    """Converged (SciPy success, or no further improvement), not budget-limited."""
    message: str


def nelder_mead_restarts(
    objective,
    start,
    neval=1000,
    chi2_tol=0.1,
    xatol=1e-6,
    max_restarts=None,
    log=None,
):
    """Minimize ``objective`` in the unit cube with repeated Nelder--Mead runs.

    Each run starts from the best point so far. The search stops when a run
    converges (SciPy's ``success``) or when two consecutive runs improve
    ``-2 log posterior`` (twice the objective) by less than ``chi2_tol``.

    Parameters
    ----------
    objective : callable
        ``objective(x)`` is minus the log posterior at a unit-cube point
        ``x``; non-finite values are rejected points.
    start : array_like
        Initial unit-cube point.
    neval : int, default=1000
        Maximum evaluations (and iterations) of each run.
    chi2_tol : float, default=0.1
        Tolerance on ``-2 log posterior``: the improvement below which a
        restart does not count, and SciPy's ``fatol`` (``chi2_tol / 2``, as
        ``fatol`` applies to the objective, ``-log posterior``).
    xatol : float, default=1e-6
        SciPy's ``xatol``; both tolerances must be met for convergence.
    max_restarts : int, optional
        Upper limit on the number of runs (no limit by default).
    log : callable, optional
        ``log(message)`` progress reports.

    Returns
    -------
    RestartResult
    """
    best_x = np.array(start, dtype=float)
    best = float(objective(best_x))
    evaluations, restarts, repeats = 1, 0, 0
    success, message = False, "maximum number of restarts reached"
    clock = time.time()
    while max_restarts is None or restarts < max_restarts:
        result = minimize(
            objective,
            best_x,
            method="Nelder-Mead",
            bounds=((0.0, 1.0),) * len(best_x),
            # fatol is on the objective (-log posterior): chi2_tol / 2 in -2 log P
            options={"fatol": 0.5 * chi2_tol, "xatol": xatol, "maxiter": neval, "maxfev": neval},
        )
        restarts += 1
        evaluations += int(result.nfev)
        improvement = 2 * (best - float(result.fun))  # in -2 log posterior
        if np.isfinite(result.fun) and result.fun < best:
            best, best_x = float(result.fun), np.array(result.x, dtype=float)
        if log is not None:
            log(f"restart {restarts}: -2 log posterior {2 * best:.4f}, improvement "
                f"{improvement:.4f}, {evaluations} evaluations, {time.time() - clock:.1f} s")
        if result.success:
            success, message = True, "Nelder-Mead converged"
            break
        repeats = repeats + 1 if improvement <= chi2_tol else 0
        if repeats >= 2:
            # two restarts in a row without real improvement
            success, message = True, f"two restarts improved -2 log posterior by less than {chi2_tol}"
            break
    return RestartResult(best_x, best, evaluations, restarts, success, message)


def least_squares_minimize(residuals, x0, n_residuals, max_nfev=200, diff_step=1e-3, log=print,
                           jac=None):
    """Bounded trust-region least squares in unit-cube coordinates.

    Parameters
    ----------
    residuals : callable
        ``residuals(x)``: whitened residuals (``sum(r**2)`` = -2 ln posterior + const), or
        ``None`` for a rejected point (bounds, star priors, training hull), which gets
        residuals of 1e3: a wall the trust region does not cross.
    x0 : ndarray
        Start, in ``[0, 1]``.
    n_residuals : int
        Length of the residual vector (for the wall).
    max_nfev : int, default=200
        Steps of SciPy's ``least_squares`` (each Jacobian costs ``len(x0)`` more calls).
    diff_step : float, default=1e-3
        Relative finite-difference step (unused with ``jac``).
    jac : callable, optional
        ``jac(x)``: the residual Jacobian (e.g. automatic derivatives of the
        JAX backend, :class:`cup1d.numerics.minimize.CompiledResiduals`);
        zero at a rejected point. Default: SciPy finite differences.

    Returns
    -------
    scipy.optimize.OptimizeResult
        With ``ncalls`` (residual evaluations) added.
    """
    from scipy.optimize import least_squares

    wall = np.full(int(n_residuals), 1e3)
    calls = [0]

    def fun(x):
        calls[0] += 1
        r = residuals(x)
        return wall if r is None else r

    options = {"diff_step": diff_step} if jac is None else {"jac": jac}
    res = least_squares(fun, np.clip(np.asarray(x0, dtype=float), 1e-6, 1 - 1e-6), bounds=(0.0, 1.0),
                        method="trf", x_scale="jac", max_nfev=int(max_nfev),
                        ftol=1e-10, xtol=1e-10, gtol=1e-10, **options)
    res.ncalls = calls[0]
    source = "finite-difference" if jac is None else "supplied"
    log(f"least squares: -2 ln P {2 * res.cost:.4f} after {res.nfev} steps, {res.ncalls} likelihood calls "
        f"({source} Jacobian, {res.njev} Jacobians; {res.message})")
    return res



def lbfgsb_minimize(cost_and_gradient, x0, n_residuals, maxiter=2000, log=print):
    """Bounded L-BFGS-B in unit-cube coordinates with exact gradients.

    Parameters
    ----------
    cost_and_gradient : callable
        ``cost_and_gradient(x)`` -> ``(0.5 * sum(r**2), gradient)``, or
        ``(None, None)`` for a rejected point (bounds, star priors, training
        hull). A rejected point gets the least-squares wall cost
        (``0.5 * n_residuals * 1e6``) and a zero gradient, so the line search
        backtracks from it.
    x0 : ndarray
        Start, in ``[0, 1]``.
    n_residuals : int
        Length of the residual vector (for the wall).
    maxiter : int, default=2000
        L-BFGS-B iterations (``maxfun`` is twice this).

    Returns
    -------
    scipy.optimize.OptimizeResult
        ``fun`` is the cost (``2 * fun`` is -2 ln P up to a constant), with
        ``ncalls`` (cost-and-gradient evaluations) and ``nwall`` (rejected
        points among them) added.
    """
    wall = 0.5 * int(n_residuals) * 1e6
    calls = [0, 0]

    def fun(x):
        calls[0] += 1
        value, grad = cost_and_gradient(x)
        if value is None:
            calls[1] += 1
            return wall, np.zeros_like(x)
        return value, grad

    res = minimize(fun, np.clip(np.asarray(x0, dtype=float), 0.0, 1.0), jac=True, method="L-BFGS-B",
                   bounds=((0.0, 1.0),) * len(x0),
                   options={"maxiter": int(maxiter), "maxfun": 2 * int(maxiter), "ftol": 1e-12,
                            "gtol": 1e-6, "maxcor": 20})
    res.ncalls, res.nwall = calls
    log(f"L-BFGS-B: -2 ln P {2 * res.fun:.4f} after {res.nit} iterations, {res.ncalls} gradient calls "
        f"({res.nwall} rejected; {res.message})")
    return res
