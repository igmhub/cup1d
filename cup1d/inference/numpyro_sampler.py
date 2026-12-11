"""NumPyro NUTS on the unit cube of a cup1d likelihood.

The sampled variables are the free unit-cube coordinates ``u`` of the
likelihood, with a ``Uniform(0, 1)`` prior each. One ``numpyro.factor`` adds
the strict log density of :mod:`cup1d.numerics.likelihood` at
``lower + (upper - lower) u``:

- ``log_like + log_prior`` inside the support (flat bounds, finite physical
  emulator inputs, training hull, valid P1D), unfloored;
- ``-inf`` outside it, never the ``min_log_like`` floor of the legacy wrappers
  (a constant plateau would let NUTS wander outside the allowed domain).

NumPyro maps ``u`` to the real line (logit) and adds that log Jacobian
itself; no manual Jacobian or duplicated Gaussian prior is added here. The
cube-to-physical Jacobian is constant, so the target in the cube is the
emcee target of :meth:`cup1d.inference.fitter.Fitter.log_prob` up to a
constant. A fitted square-root amplitude (``otype: square``) is sampled
uniformly in its own (square-root) coordinate, exactly as emcee does.

Coordinates in ``fixed`` are not sampled: they are put back at their values
before every evaluation. Independent chains keep explicit ``(chain, draw)``
axes; they are not emcee walkers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np


@dataclass
class NutsSettings:
    """Warmup, chain and NUTS settings.

    ``chain_method``: ``"sequential"`` (default), ``"vectorized"`` or
    ``"parallel"`` (needs one JAX device per chain, e.g.
    ``XLA_FLAGS=--xla_force_host_platform_device_count=N`` before importing
    JAX). ``forward_mode_differentiation`` uses ``jax.jacfwd`` for the
    gradient; reverse mode (default) is faster for this scalar density
    (DR1+hires baseline: 27 ms against 375 ms per value and gradient).
    """

    num_warmup: int = 500
    num_samples: int = 500
    num_chains: int = 4
    seed: int = 0
    target_accept_prob: float = 0.8
    max_tree_depth: int = 10
    dense_mass: bool = True
    chain_method: str = "sequential"
    forward_mode_differentiation: bool = False
    progress_bar: bool = False
    extra: dict = field(default_factory=dict)


def chain_keys(seed, num_chains):
    """One PRNG key per chain, split from ``PRNGKey(seed)``."""
    import jax

    return jax.random.split(jax.random.PRNGKey(int(seed)), int(num_chains))


def build_model(log_density_cube, n_dim, fixed=None):
    """NumPyro model over the free cube coordinates.

    Parameters
    ----------
    log_density_cube : callable
        Strict scalar log density of a full unit-cube point (JAX traceable).
    n_dim : int
        Number of cube coordinates of the likelihood.
    fixed : dict[int, float], optional
        Cube coordinates held at the given values (not sampled).

    Returns
    -------
    model : callable
        The NumPyro model (site ``"u"``: the sampled coordinates).
    expand : callable
        ``u_free -> u`` (full cube point; works for leading batch axes).
    free : ndarray
        Indices of the sampled coordinates.
    """
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist

    fixed = {} if fixed is None else {int(k): float(v) for k, v in fixed.items()}
    free = np.array([ii for ii in range(n_dim) if ii not in fixed], dtype=int)
    base = np.zeros(n_dim)
    for ii, value in fixed.items():
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"fixed cube coordinate {ii} = {value} outside [0, 1]")
        base[ii] = value
    base = jnp.asarray(base)
    free_j = jnp.asarray(free)

    def expand(u_free):
        u_free = jnp.asarray(u_free)
        full = jnp.broadcast_to(base, u_free.shape[:-1] + (n_dim,))
        return full.at[..., free_j].set(u_free)

    def model():
        u = numpyro.sample("u", dist.Uniform(0.0, 1.0).expand([len(free)]).to_event(1))
        numpyro.factor("log_density", log_density_cube(expand(u)))

    return model, expand, free


def run_nuts(log_density_cube, n_dim, init_cube, settings=None, fixed=None, log=print,
             cube_covariance=None):
    """Sample a strict cube log density with NUTS.

    Parameters
    ----------
    log_density_cube : callable
        Strict scalar log density of a full unit-cube point.
    n_dim : int
        Number of cube coordinates.
    init_cube : array-like, shape ``(num_chains, n_dim)``
        Starting points, strictly inside the cube and inside the support
        (checked here: a start with a non-finite density raises).
    settings : NutsSettings, optional
    fixed : dict[int, float], optional
        Coordinates not sampled (see :func:`build_model`).
    cube_covariance : array-like, shape ``(n_dim, n_dim)``, optional
        Approximate posterior covariance in cube coordinates (e.g. the inverse
        Gauss-Newton curvature). Mapped to the sampler's logit space at the
        mean start (``dz = du / (u (1 - u))``) as the initial inverse mass
        matrix; warmup adapts it further. Default: identity.

    Returns
    -------
    dict
        ``cube`` ``(chain, draw, n_dim)`` (full points, fixed coordinates
        included), ``potential_energy`` (transformed space, ``(chain,
        draw)``), the NUTS extra fields (``diverging``, ``num_steps``,
        ``accept_prob``, ``energy``, ``tree_depth``, ``step_size``,
        ``inverse_mass_matrix`` (final, per chain)), ``seconds`` (warmup and sampling, with
        compilation), ``settings`` and ``free``.
    """
    import jax
    import jax.numpy as jnp
    from numpyro.infer import MCMC, NUTS

    settings = NutsSettings() if settings is None else settings
    model, expand, free = build_model(log_density_cube, n_dim, fixed)
    init_cube = np.atleast_2d(np.asarray(init_cube, dtype=float))
    if init_cube.shape != (settings.num_chains, n_dim):
        raise ValueError(f"init_cube must be (num_chains, n_dim) = {(settings.num_chains, n_dim)}")
    init_free = init_cube[:, free]
    if np.any(init_free <= 0) or np.any(init_free >= 1):
        raise ValueError("starting points must be strictly inside the unit cube")
    density = jax.jit(lambda u: log_density_cube(expand(u)))
    start_values = np.array([float(density(jnp.asarray(u))) for u in init_free])
    if not np.all(np.isfinite(start_values)):
        raise ValueError(f"starting points outside the support: log density {start_values}")

    mass = {}
    if cube_covariance is not None:
        centre = init_free.mean(axis=0)
        scale = 1.0 / (centre * (1.0 - centre))
        cov = np.asarray(cube_covariance, dtype=float)[np.ix_(free, free)] * np.outer(scale, scale)
        mass["inverse_mass_matrix"] = jnp.asarray(cov if settings.dense_mass else np.diag(cov))
    kernel = NUTS(model, **mass, target_accept_prob=settings.target_accept_prob,
                  max_tree_depth=settings.max_tree_depth, dense_mass=settings.dense_mass,
                  forward_mode_differentiation=settings.forward_mode_differentiation)
    mcmc = MCMC(kernel, num_warmup=settings.num_warmup, num_samples=settings.num_samples,
                num_chains=settings.num_chains, chain_method=settings.chain_method,
                progress_bar=settings.progress_bar)
    keys = chain_keys(settings.seed, settings.num_chains)
    fields = ("diverging", "num_steps", "accept_prob", "energy", "potential_energy",
              "adapt_state.step_size", "adapt_state.inverse_mass_matrix")
    clock = time.perf_counter()
    # init_params: one start per chain, in NumPyro's unconstrained (logit) space
    init_params = {"u": jnp.log(init_free) - jnp.log1p(-init_free)}
    if settings.num_chains == 1:
        keys, init_params = keys[0], {"u": init_params["u"][0]}
    mcmc.run(keys, init_params=init_params, extra_fields=fields)
    jax.block_until_ready(mcmc.get_samples())
    seconds = time.perf_counter() - clock
    samples = np.asarray(mcmc.get_samples(group_by_chain=True)["u"])
    extra = {}
    for name, value in mcmc.get_extra_fields(group_by_chain=True).items():
        if isinstance(value, dict):  # inverse mass matrix: {("u",): array}
            (value,) = value.values()
        extra[name] = np.asarray(value)
    cube = np.asarray(expand(samples))
    num_steps = extra["num_steps"]
    out = {
        "cube": cube,
        "potential_energy": extra["potential_energy"],
        "diverging": extra["diverging"].astype(bool),
        "num_steps": num_steps,
        "tree_depth": np.ceil(np.log2(num_steps + 1)).astype(int),
        "accept_prob": extra["accept_prob"],
        "energy": extra["energy"],
        "step_size": extra["adapt_state.step_size"],
        # adapted inverse mass matrix of each chain (logit space; constant after warmup)
        "inverse_mass_matrix": extra["adapt_state.inverse_mass_matrix"][:, -1],
        "seconds": seconds,
        "settings": settings,
        "free": free,
        "init_cube": init_cube,
    }
    log(f"NUTS: {settings.num_chains} chains x ({settings.num_warmup} warmup + "
        f"{settings.num_samples} draws) in {seconds:.1f} s; divergences "
        f"{int(out['diverging'].sum())}, max tree depth reached "
        f"{int((out['tree_depth'] >= settings.max_tree_depth).sum())} times")
    return out


# ---------------------------------------------------------------- diagnostics


def _rank_normalize(draws):
    """Rank-normalized draws (Vehtari et al. 2021), same ``(chain, draw)`` shape."""
    from scipy.special import ndtri
    from scipy.stats import rankdata

    ranks = rankdata(draws, method="average").reshape(draws.shape)
    return ndtri((ranks - 0.375) / (draws.size + 0.25))


def _split(draws):
    n = draws.shape[1] // 2
    return np.concatenate([draws[:, :n], draws[:, -n:]], axis=0)


def _rhat(draws):
    draws = _split(draws)
    n = draws.shape[1]
    within = draws.var(axis=1, ddof=1).mean()
    between = n * draws.mean(axis=1).var(ddof=1)
    return np.sqrt(((n - 1) / n * within + between / n) / within)


def _ess(draws):
    from numpyro.diagnostics import effective_sample_size

    return float(effective_sample_size(_split(draws)))


def rank_rhat(draws):
    """Rank-normalized split R-hat: max of bulk and folded (tail) versions."""
    draws = np.asarray(draws, dtype=float)
    bulk = _rhat(_rank_normalize(draws))
    folded = _rhat(_rank_normalize(np.abs(draws - np.median(draws))))
    return float(max(bulk, folded))


def bulk_ess(draws):
    """Bulk ESS: ESS of the rank-normalized split chains."""
    return _ess(_rank_normalize(np.asarray(draws, dtype=float)))


def tail_ess(draws):
    """Tail ESS: minimum ESS of the 5% and 95% quantile indicators."""
    draws = np.asarray(draws, dtype=float)
    values = []
    for q in (0.05, 0.95):
        indicator = (draws <= np.quantile(draws, q)).astype(float)
        values.append(_ess(indicator))
    return float(min(values))


def mcse_mean(draws):
    """Monte Carlo standard error of the mean (ESS of the draws)."""
    draws = np.asarray(draws, dtype=float)
    return float(draws.std(ddof=1) / np.sqrt(_ess(draws)))


def e_bfmi(energy):
    """Energy Bayesian fraction of missing information, one value per chain."""
    energy = np.asarray(energy, dtype=float)
    return np.sum(np.diff(energy, axis=1) ** 2, axis=1) / np.sum(
        (energy - energy.mean(axis=1, keepdims=True)) ** 2, axis=1)


def summarize(draws, names, result=None):
    """Per-parameter diagnostics of ``(chain, draw, n)`` draws.

    Returns a dict: ``per_parameter`` (mean, sd, MCSE, quantiles, rank R-hat,
    bulk/tail ESS by name) and, with ``result`` from :func:`run_nuts`, the
    sampler diagnostics (divergences, tree-depth saturation, acceptance,
    E-BFMI, gradient evaluations).
    """
    draws = np.asarray(draws, dtype=float)
    per = {}
    for ii, name in enumerate(names):
        x = draws[..., ii]
        if np.ptp(x) == 0:
            per[name] = {"fixed": float(x.flat[0])}
            continue
        per[name] = {
            "mean": float(x.mean()), "sd": float(x.std(ddof=1)), "mcse_mean": mcse_mean(x),
            "q05": float(np.quantile(x, 0.05)), "q50": float(np.quantile(x, 0.5)),
            "q95": float(np.quantile(x, 0.95)),
            "rhat": rank_rhat(x), "ess_bulk": bulk_ess(x), "ess_tail": tail_ess(x),
        }
    varied = [v for v in per.values() if "rhat" in v]
    out = {
        "per_parameter": per,
        "max_rhat": max(v["rhat"] for v in varied) if varied else None,
        "min_ess_bulk": min(v["ess_bulk"] for v in varied) if varied else None,
        "min_ess_tail": min(v["ess_tail"] for v in varied) if varied else None,
    }
    if result is not None:
        settings = result["settings"]
        out.update({
            "divergences": int(result["diverging"].sum()),
            "divergences_per_chain": result["diverging"].sum(axis=1).tolist(),
            "tree_depth_saturated": int((result["tree_depth"] >= settings.max_tree_depth).sum()),
            "mean_accept_prob": float(result["accept_prob"].mean()),
            "mean_num_steps": float(result["num_steps"].mean()),
            "gradient_evaluations_sampling": int(result["num_steps"].sum()),
            "e_bfmi": e_bfmi(result["energy"]).tolist(),
            "step_size": np.asarray(result["step_size"])[:, -1].tolist(),
            "seconds": float(result["seconds"]),
        })
        if varied:
            out["ess_bulk_per_second"] = out["min_ess_bulk"] / out["seconds"]
    return out


def gates(summary, rhat=1.01, ess=400):
    """Validation gates of the plan: R-hat, bulk/tail ESS, divergences, saturation."""
    checks = {
        f"max rank R-hat < {rhat}": summary["max_rhat"] < rhat,
        f"min bulk ESS >= {ess}": summary["min_ess_bulk"] >= ess,
        f"min tail ESS >= {ess}": summary["min_ess_tail"] >= ess,
        "no divergences": summary.get("divergences", 0) == 0,
        "no tree-depth saturation": summary.get("tree_depth_saturated", 0) == 0,
    }
    if "e_bfmi" in summary:
        checks["E-BFMI > 0.3 in every chain"] = bool(np.min(summary["e_bfmi"]) > 0.3)
    return checks


# ---------------------------------------------------------------- cup1d adapter


class LikelihoodNuts:
    """NUTS for a built cup1d ``Likelihood`` (JAX backend of T6).

    Parameters
    ----------
    like : cup1d.likelihood.likelihood.Likelihood
        Built likelihood (DR1+hires baseline contract of
        :func:`cup1d.numerics.likelihood.prepare_likelihood`).
    fixed : dict[str, float], optional
        Parameters held fixed, by name, at the given unit-cube coordinate.
    """

    def __init__(self, like, fixed=None):
        import jax

        from cup1d.numerics.backend import get_backend
        from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

        self.backend = get_backend("jax")
        self.prepared = prepare_likelihood(like, self.backend)
        self.names = list(self.prepared.names)
        evaluate, to_physical = build_log_density(self.prepared, self.backend)
        self._evaluate = evaluate
        self._to_physical = to_physical
        self.log_density_cube = lambda u: evaluate(to_physical(u))["log_density"][0]
        unknown = set(fixed or {}) - set(self.names)
        if unknown:
            raise ValueError(f"unknown fixed parameters {sorted(unknown)}")
        self.fixed = {self.names.index(name): float(value) for name, value in (fixed or {}).items()}
        self._batch = jax.jit(lambda u: _blob_rows(evaluate(to_physical(u))))
        self.blob_names = None

    def run(self, init_cube, settings=None, log=print, cube_covariance=None):
        """Sample; returns :func:`run_nuts` output plus ordinary cup1d quantities.

        Adds ``physical`` ``(chain, draw, n)``, ``log_posterior`` (ordinary
        cup1d log posterior: log likelihood plus Gaussian priors, physical
        coordinates; not the potential energy), ``chi2``, ``support`` and
        ``blobs`` (dict of ``(chain, draw)`` arrays, in the order of the
        likelihood blobs).
        """
        result = run_nuts(self.log_density_cube, len(self.names), init_cube, settings,
                          fixed=self.fixed, log=log, cube_covariance=cube_covariance)
        result.update(self.evaluate_draws(result["cube"]))
        result["names"] = self.names
        return result

    def evaluate_draws(self, cube, chunk=64):
        """Ordinary cup1d quantities of ``(..., n)`` cube draws."""
        import jax.numpy as jnp

        cube = np.asarray(cube, dtype=float)
        flat = cube.reshape(-1, cube.shape[-1])
        rows = []
        for start in range(0, len(flat), chunk):
            block = flat[start:start + chunk]
            pad = chunk - len(block)
            padded = np.concatenate([block, np.repeat(block[-1:], pad, axis=0)]) if pad else block
            out = self._batch(jnp.asarray(padded))
            rows.append({key: np.asarray(value)[:len(block)] for key, value in out.items()})
        merged = {key: np.concatenate([row[key] for row in rows]).reshape(cube.shape[:-1] + np.shape(rows[0][key])[1:])
                  for key in rows[0]}
        blobs = {key[5:]: merged.pop(key) for key in list(merged) if key.startswith("blob_")}
        merged["blobs"] = blobs
        merged["physical"] = np.asarray(self._to_physical(jnp.asarray(cube)))
        return merged


def _blob_rows(out):
    rows = {"log_posterior": out["log_density"], "chi2": out["chi2"],
            "log_prior": out["log_prior"], "support": out["support"]}
    for name, value in out["blob"].items():
        rows["blob_" + name] = value
    return rows
