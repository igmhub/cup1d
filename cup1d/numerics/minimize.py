"""Compiled residuals and automatic Jacobians for the existing minimizer.

:class:`CompiledResiduals` gives SciPy's bounded trust-region least squares
(:func:`cup1d.inference.minimize.least_squares_minimize`) the same whitened
residual as :meth:`Likelihood.whitened_residuals` (``W (data - model)`` with
``W.T W`` the joint inverse covariance, plus Gaussian-prior residuals) and
its exact Jacobian in unit-cube coordinates, from one compiled JAX call. The
host keeps the SciPy driver; the device evaluates residual, Jacobian and
support together, cached on the last requested point so SciPy's separate
``fun``/``jac`` requests cost one evaluation.

Points outside the support (bounds, physical inputs, training hull, invalid
P1D) return ``None`` (the minimizer's wall); there the Jacobian is zero.
"""

from __future__ import annotations

import time

import numpy as np

from .backend import get_backend
from .likelihood import build_log_density, prepare_likelihood


class CompiledResiduals:
    """Whitened residuals, Jacobians and log posteriors of a baseline likelihood.

    Parameters
    ----------
    like : cup1d.likelihood.likelihood.Likelihood
        Built DR1+hires likelihood.
    mode : {"jacfwd", "jacrev"}, default "jacfwd"
        Jacobian accumulation (forward suits 53 parameters x 802 residuals).
    """

    def __init__(self, like, mode="jacfwd"):
        import jax
        import jax.numpy as jnp
        from scipy.linalg import cholesky

        self.backend = get_backend("jax")
        self.prepared = prepare_likelihood(like, self.backend)
        evaluate, to_physical = build_log_density(self.prepared, self.backend)
        self.names = self.prepared.names
        self.n = len(self.names)
        whiten = jnp.asarray(cholesky(np.asarray(self.prepared.inverse_cov, dtype=float), lower=True).T)
        prior = self.prepared.gauss_sigma
        if prior is not None:
            ok = np.isfinite(np.asarray(prior)) & (np.asarray(prior) > 0)
            prior_index = np.flatnonzero(ok)
        self.n_residuals = whiten.shape[0] + (0 if prior is None else len(prior_index))

        def residual(cube):
            out = evaluate(to_physical(cube))
            r = whiten @ out["residual"][0]
            if prior is not None:
                theta = to_physical(cube)
                r = jnp.concatenate([r, (theta[prior_index] - self.prepared.gauss_mean[prior_index])
                                     / prior[prior_index]])
            return r, (out["support"][0], out["legacy_log_posterior"][0], out["chi2"][0])

        accumulate = jax.jacfwd if mode == "jacfwd" else jax.jacrev
        self._value = jax.jit(residual)
        self._value_and_jacobian = jax.jit(
            lambda cube: (accumulate(lambda c: residual(c)[0])(cube), residual(cube)))
        self._predict = jax.jit(lambda cube: evaluate(to_physical(cube))["binned"])
        self._predict_jacobian = jax.jit(jax.jacfwd(lambda cube: evaluate(to_physical(cube))["binned"]))
        self._evaluate = jax.jit(lambda cube: evaluate(to_physical(cube)))

        def batch_posterior(cubes):
            out = evaluate(to_physical(cubes))
            keys = ("legacy_log_posterior", "legacy_blob", "support", "chi2", "log_density",
                    # analytic marginalization of R_coeff (chi2 is then -2 ln L_marg)
                    "chi2_profile", "objective_profile", "marg_best")
            return {key: out[key] for key in keys if key in out}

        self._batch_posterior = jax.jit(batch_posterior)
        self._derived_function = None
        self._to_physical = to_physical

        marginalized = bool(self.prepared.marg_names)

        def cost(cube):
            if marginalized:
                # analytic marginalization: -ln P = chi2_marg / 2 - ln prior (chi2_marg includes ln det F);
                # the residual at the conditional best fit (least squares) is not this posterior
                out = evaluate(to_physical(cube))
                return 0.5 * out["chi2"][0] - out["log_prior"][0], out["support"][0]
            r, (support, _, _) = residual(cube)
            return 0.5 * jnp.sum(r**2), support

        # reverse mode: one backward pass for the gradient of the scalar cost (L-BFGS-B)
        self._cost_and_gradient = jax.jit(jax.value_and_grad(cost, has_aux=True))
        # exact curvature of -ln P (forward over reverse; compiled at first use)
        self._hessian = jax.jit(jax.hessian(lambda cube: cost(cube)[0]))
        def star(cube):
            blob = evaluate(to_physical(cube))["legacy_blob"]
            return jnp.stack([jnp.ravel(blob[name])[0] for name in ("Delta2_star", "n_star")])

        self._star_jacobian = jax.jit(jax.jacfwd(star))
        self.n_gradient = 0
        self._cache_key = None
        self._cache = None
        self.n_value = 0
        self.n_jacobian = 0
        self.seconds = 0.0

    def _full(self, x, base, index):
        if index is None:
            return np.asarray(x, dtype=float)
        full = np.array(base, dtype=float, copy=True)
        full[index] = x
        return full

    def _evaluate_with_jacobian(self, cube):
        key = cube.tobytes()
        if self._cache_key != key:
            start = time.perf_counter()
            jac, (r, (support, log_post, chi2)) = self._value_and_jacobian(cube)
            jac.block_until_ready()
            self.seconds += time.perf_counter() - start
            self.n_jacobian += 1
            self._cache_key = key
            self._cache = (np.asarray(r), np.asarray(jac), bool(support))
        return self._cache

    def residuals(self, x, base=None, index=None):
        """Whitened residuals at cube point ``x`` (or ``None`` outside the support)."""
        cube = self._full(x, base, index)
        start = time.perf_counter()
        r, (support, _, _) = self._value(cube)
        r = np.asarray(r)
        self.seconds += time.perf_counter() - start
        self.n_value += 1
        return r if bool(support) and np.all(np.isfinite(r)) else None

    def jacobian(self, x, base=None, index=None):
        """Residual Jacobian in the coordinates of ``x`` (zero outside the support)."""
        cube = self._full(x, base, index)
        r, jac, support = self._evaluate_with_jacobian(cube)
        if not support or not np.all(np.isfinite(jac)):
            return np.zeros((self.n_residuals, len(x)))
        return jac if index is None else jac[:, index]

    def cost_and_gradient(self, x, base=None, index=None):
        """``-ln P`` (``0.5 * sum(r**2)``; with analytic marginalization ``chi2_marg / 2``) and its gradient.

        Same objective as the least-squares cost (``-ln P`` up to a constant) without marginalization;
        reverse-mode gradient. ``(None, None)`` outside the support.
        """
        cube = self._full(x, base, index)
        start = time.perf_counter()
        (value, support), grad = self._cost_and_gradient(cube)
        value, grad = float(value), np.asarray(grad)
        self.seconds += time.perf_counter() - start
        self.n_gradient += 1
        if not bool(support) or not np.isfinite(value) or not np.all(np.isfinite(grad)):
            return None, None
        return value, (grad if index is None else grad[index])

    def hessian(self, cube):
        """Exact Hessian of ``-ln P`` (= ``0.5 sum r**2``) in unit-cube coordinates.

        Includes the second-order residual term that Gauss-Newton drops, and
        the Gaussian priors; not the flat priors (added by the error
        estimator). ``(n, n)``.
        """
        return np.asarray(self._hessian(np.asarray(cube, dtype=float)))

    def star_jacobian(self, cube):
        """Exact Jacobian ``d(Delta2_star, n_star) / d cube`` (unblinded), ``(2, n)``."""
        return np.asarray(self._star_jacobian(np.asarray(cube, dtype=float)))

    def log_posterior(self, cube):
        """Legacy (floored) log posterior and chi2 at one cube point."""
        _, (support, log_post, chi2) = self._value(np.asarray(cube, dtype=float))
        return float(log_post), float(chi2), bool(support)

    def evaluate_batch(self, cubes):
        """Full T6 evaluation of a ``(n, n_free)`` batch of cube points (compiled once per n).

        Returns ``legacy_log_posterior``, ``legacy_blob``, ``support``,
        ``chi2`` and ``log_density`` of
        :func:`cup1d.numerics.likelihood.build_log_density`: emcee's batch
        posterior with the JAX backend.
        """
        self.n_value += 1
        return self._batch_posterior(cubes)

    def derived_batch(self, cubes):
        """Derived quantities of a ``(n, n_free)`` batch of cube points.

        Returns ``(out, z, labels)``: ``out`` as
        :func:`cup1d.numerics.projection.build_derived_model` (NumPy arrays),
        the emulator redshifts and the Arinyo coefficient names. Compiled once
        per batch size.
        """
        import jax
        import jax.numpy as jnp

        from cup1d.numerics.projection import build_derived_model

        if self._derived_function is None:
            derived, z, labels = build_derived_model(self.prepared.forward, self.backend)
            to_physical = self._to_physical
            self._derived_function = (jax.jit(lambda cubes: derived(to_physical(cubes))), z, labels)
        function, z, labels = self._derived_function
        out = jax.tree_util.tree_map(np.asarray, function(jnp.asarray(cubes)))
        return out, z, labels

    def prediction_jacobians(self, cube, keys):
        """``d(binned model of key)/d(cube)`` for each data set, flattened by redshift."""
        jac = self._predict_jacobian(np.asarray(cube, dtype=float))
        return [np.concatenate([np.asarray(row)[0] for row in jac[key]], axis=0) for key in keys]


def gauss_newton_hessian(fitter, compiled, cube=None):
    """Gauss--Newton curvature in unit-cube coordinates from the JAX Jacobian.

    Same covariance blocks as :meth:`Fitter._gauss_newton_hessian`
    (:func:`cup1d.inference.curvature.p1d_blocks`): the joint covariance of
    the chi2, including the DESI x hires cross-covariance (shared emulator
    error). Gaussian prior curvature is added as in the Fitter; flat-prior
    curvature is added by the error estimator, not here. No hull check (model
    derivatives only).
    """
    from cup1d.inference.curvature import gauss_newton_curvature, p1d_blocks

    like = fitter.like
    cube = fitter.mle_cube if cube is None else np.asarray(cube, dtype=float)
    blocks = p1d_blocks(like)
    if any(len(indices) != len(like.data[key].z) for block in blocks for key, indices in block.members):
        raise ValueError("the JAX Gauss-Newton expects full-covariance blocks")
    keys = [key for block in blocks for key, _ in block.members]
    by_key = dict(zip(keys, compiled.prediction_jacobians(cube, keys)))
    jacobians = [np.concatenate([by_key[key] for key, _ in block.members], axis=0) for block in blocks]
    hessian = gauss_newton_curvature(jacobians, [block.solve for block in blocks])
    if like.Gauss_priors is not None:
        scales = np.asarray([p["max_value"] - p["min_value"] for p in like.free_params.values()])
        hessian = hessian + np.diag((scales / like.Gauss_priors) ** 2)
    return hessian
