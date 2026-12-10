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
                  "n_bisect": 20},
    "errors": {"method": "gauss_newton", "step": 1e-4, "flat_prior_curvature": True},
    "mcmc": {"init_scale": 1.0, "init_rms": 0.01, "init_max_sigma": 0.05, "init_region_prob": 0.68, "converged_steps_over_tau": 50,
             "convergence_check_every": 500, "convergence_tau_rtol": 0.05,
             "adaptive_burn_in": True, "burn_in_chunk": 250, "burn_in_nsigma": 3.0,
             # adaptive burn-in of at least this many autocorrelation times
             "burn_in_min_tau": 3.0,
             "convergence_first_check": 3000, "adaptive_thin": True,
             # emcee proposal: "stretch" (emcee default) or "de" (differential
             # evolution, emcee DEMove; never DESnookerMove, which is biased)
             "moves": "stretch"},
}


def inference_setting(args, section, name):
    """A numerical setting of the inference from the configuration.

    Parameters
    ----------
    args : cup1d.configuration.args.Args or None
        Resolved configuration.
    section : {"minimizer", "errors", "mcmc"}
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
