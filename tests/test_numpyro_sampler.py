"""T8: NumPyro NUTS on the unit cube targets the intended measure.

Known targets (no model assets): uniform cube, Gaussian priors on physical
bounded coordinates, fixed coordinates, a fitted square-root amplitude and a
hard support cut (strict -inf), compared with exact distributions.
"""

import numpy as np
import pytest

jax = pytest.importorskip("jax")
pytest.importorskip("numpyro")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from scipy import stats  # noqa: E402

from cup1d.inference.numpyro_sampler import (  # noqa: E402
    NutsSettings, build_model, bulk_ess, chain_keys, gates, rank_rhat, run_nuts, summarize)

SETTINGS = dict(num_warmup=500, num_samples=1500, num_chains=4, chain_method="sequential")


def _starts(n_dim, seed=1, n=4):
    return np.random.default_rng(seed).uniform(0.2, 0.8, size=(n, n_dim))


def _run(log_density_cube, n_dim, fixed=None, seed=0, **kw):
    settings = NutsSettings(seed=seed, **{**SETTINGS, **kw})
    starts = _starts(n_dim)
    for ii, value in (fixed or {}).items():
        starts[:, ii] = value
    return run_nuts(log_density_cube, n_dim, starts, settings, fixed=fixed, log=lambda *a: None)


def _ks_ok(x, cdf):
    """KS at 1e-3 on draws thinned to about one per effective sample.

    The draws of each chain are autocorrelated: thinning by the bulk ESS keeps
    the KS null distribution (a fixed thinning makes the test too strict).
    """
    x = np.atleast_2d(x)
    ess = bulk_ess(x)
    step = max(1, int(np.ceil(x.size / ess)))
    return stats.kstest(x.reshape(-1)[::step], cdf).pvalue > 1e-3


def test_flat_cube_is_uniform():
    """Uniform(0,1) site + zero factor: the logit Jacobian is NumPyro's, not ours."""
    out = _run(lambda u: jnp.zeros(()), 3)
    for ii in range(3):
        assert _ks_ok(out["cube"][..., ii], stats.uniform.cdf)
    s = summarize(out["cube"], ["a", "b", "c"], out)
    assert s["max_rhat"] < 1.01 and s["divergences"] == 0


def test_gaussian_prior_on_bounded_physical():
    """Gaussian prior on a physical coordinate within flat bounds = truncated normal."""
    lower, upper, mean, sigma = -1.0, 3.0, 0.5, 0.7

    def density(u):
        theta = lower + (upper - lower) * u
        return -0.5 * jnp.sum(((theta - mean) / sigma) ** 2)

    out = _run(density, 2)
    theta = lower + (upper - lower) * out["cube"]
    truth = stats.truncnorm((lower - mean) / sigma, (upper - mean) / sigma, loc=mean, scale=sigma)
    for ii in range(2):
        assert _ks_ok(theta[..., ii], truth.cdf)
        assert abs(theta[..., ii].mean() - truth.mean()) < 4 * summarize(theta[..., ii:ii + 1], ["x"])["per_parameter"]["x"]["mcse_mean"]


def test_fixed_coordinates_are_reconstructed():
    """Fixed coordinates are not sampled, stay at their value and enter the density."""
    def density(u):
        # the free coordinate is Gaussian around the fixed one
        return -0.5 * ((u[0] - u[1]) / 0.05) ** 2

    out = _run(density, 2, fixed={1: 0.3})
    assert np.all(out["cube"][..., 1] == 0.3)
    assert list(out["free"]) == [0]
    truth = stats.truncnorm(-0.3 / 0.05, 0.7 / 0.05, loc=0.3, scale=0.05)
    assert _ks_ok(out["cube"][..., 0], truth.cdf)
    model, expand, free = build_model(density, 3, fixed={2: 0.9})
    assert np.allclose(expand(jnp.array([[0.1, 0.2]])), [[0.1, 0.2, 0.9]])
    with pytest.raises(ValueError):
        build_model(density, 2, fixed={0: 1.5})


def test_square_amplitude_prior():
    """``otype: square``: the fitted root a is uniform, so A = a**2 has P(A < x) = sqrt(x).

    With a likelihood on A the cube target is L(a**2) da (no extra Jacobian),
    as in emcee; check the exact posterior of a by quadrature.
    """
    out = _run(lambda u: jnp.zeros(()), 1)
    amplitude = out["cube"][..., 0] ** 2
    assert _ks_ok(amplitude, lambda x: np.sqrt(np.clip(x, 0, 1)))

    def density(u):
        return -0.5 * ((u[0] ** 2 - 0.1) / 0.05) ** 2

    out = _run(density, 1, seed=3)
    grid = np.linspace(0, 1, 200001)
    pdf = np.exp(-0.5 * ((grid**2 - 0.1) / 0.05) ** 2)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    assert _ks_ok(out["cube"][..., 0], lambda x: np.interp(x, grid, cdf))
    a = out["cube"][..., 0]
    mcse = summarize(a[..., None], ["a"])["per_parameter"]["a"]["mcse_mean"]
    assert abs(a.mean() - (grid * pdf).sum() / pdf.sum()) < 4 * mcse


def test_strict_support_cut():
    """-inf outside a half-plane (as the training hull): the target is the cut Gaussian."""
    cov = np.array([[0.02, 0.01], [0.01, 0.03]])
    icov = jnp.asarray(np.linalg.inv(cov))
    centre = jnp.array([0.5, 0.5])

    def density(u):
        d = u - centre
        return jnp.where(u[0] + u[1] < 1.1, -0.5 * d @ icov @ d, -jnp.inf)

    settings = NutsSettings(seed=5, **SETTINGS)
    starts = np.random.default_rng(2).uniform(0.3, 0.5, size=(4, 2))
    out = run_nuts(density, 2, starts, settings, log=lambda *a: None)
    x = out["cube"].reshape(-1, 2)
    assert np.all(x.sum(axis=1) < 1.1)
    # exact moments by quadrature on the cube
    g = np.linspace(0, 1, 1001)
    X, Y = np.meshgrid(g, g, indexing="ij")
    D = np.stack([X - 0.5, Y - 0.5], -1)
    w = np.exp(-0.5 * np.einsum("...i,ij,...j", D, np.asarray(icov), D)) * (X + Y < 1.1)
    w /= w.sum()
    exact = np.array([(w * X).sum(), (w * Y).sum()])
    s = summarize(out["cube"], ["x", "y"], out)
    for ii, name in enumerate("xy"):
        assert abs(s["per_parameter"][name]["mean"] - exact[ii]) < 4 * s["per_parameter"][name]["mcse_mean"]
    # divergences at the hard wall are expected and reported, not hidden
    assert "divergences" in s
    # the same measure as emcee on the same cube log density (cup1d's emcee target)
    emcee = pytest.importorskip("emcee")
    f = jax.jit(density)
    log_prob = lambda u: float(f(jnp.asarray(u))) if np.all((u > 0) & (u < 1)) else -np.inf
    np.random.seed(3)
    sampler = emcee.EnsembleSampler(16, 2, log_prob)
    sampler.run_mcmc(np.random.default_rng(4).uniform(0.3, 0.5, size=(16, 2)), 3000)
    chain = sampler.get_chain(discard=500)
    tau = max(1.0, float(np.max(sampler.get_autocorr_time(discard=500, tol=0))))
    for ii, name in enumerate("xy"):
        mcse_emcee = chain[..., ii].std() / np.sqrt(chain[..., ii].size / tau)
        combined = np.hypot(mcse_emcee, s["per_parameter"][name]["mcse_mean"])
        assert abs(chain[..., ii].mean() - s["per_parameter"][name]["mean"]) < 4 * combined


def test_seeds_and_starts():
    keys = np.asarray(chain_keys(7, 4))
    assert keys.shape[0] == 4 and len({tuple(np.ravel(k)) for k in keys}) == 4
    a = _run(lambda u: -0.5 * jnp.sum(((u - 0.5) / 0.1) ** 2), 2, seed=11, num_warmup=100, num_samples=50)
    b = _run(lambda u: -0.5 * jnp.sum(((u - 0.5) / 0.1) ** 2), 2, seed=11, num_warmup=100, num_samples=50)
    assert np.array_equal(a["cube"], b["cube"])
    assert not np.array_equal(a["cube"][0], a["cube"][1])
    with pytest.raises(ValueError, match="outside the support"):
        run_nuts(lambda u: jnp.where(u[0] < 0.1, 0.0, -jnp.inf), 1, np.full((4, 1), 0.5),
                 NutsSettings(**SETTINGS), log=lambda *a: None)


def test_diagnostics_detect_nonmixing():
    rng = np.random.default_rng(0)
    good = rng.normal(size=(4, 1000))
    bad = good + np.arange(4)[:, None]
    assert rank_rhat(good) < 1.01 and rank_rhat(bad) > 1.1
    s = summarize(good[..., None], ["x"])
    assert all(gates({**s, "divergences": 0, "tree_depth_saturated": 0}).values()) is True
