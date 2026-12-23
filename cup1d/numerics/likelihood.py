"""Complete prepared DR1+hires log density (NumPy or JAX).

One pure function from the ordered physical free parameters (or unit-cube
coordinates) to the log likelihood, log prior, support and blobs of the
native :class:`cup1d.likelihood.likelihood.Likelihood`:

- forward model of :mod:`cup1d.numerics.projection` (T2--T5);
- residual ``data - model`` concatenated over ``like.joint_keys`` in the
  likelihood's data order, with the prepared joint inverse covariance
  (``covariance_method: inverse``; ``include_logdet: false``). A Cholesky
  whitening of the same joint covariance is prepared as an independent
  check (:func:`build_log_density`, ``whitened_residual``);
- with ``analytic_marg`` over ``R_coeff`` (``R_form: linear``): ``chi2`` is
  ``-2 ln`` of the likelihood marginalized over the coefficients
  (``chi2(a=0) - g' F^-1 g + ln det F``); ``chi2_profile`` is the data chi2 at
  their conditional best fit and ``residual`` the residual there;
- support without row filtering: flat bounds, finite physical emulator
  inputs, the training hull as fixed half-plane inequalities at every
  redshift (``hull_reject: true``), finite positive projected P1D and a
  finite chi2;
- ``log_density`` (strict: ``-inf`` outside the support, unfloored inside)
  for gradient-based samplers, and ``legacy_log_posterior`` (the
  ``min_log_like`` floor of ``Likelihood.log_prob_and_blobs_batch``).

Hull counters, blinding, dictionaries and the legacy tuple outputs stay
outside the compiled function.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import Backend
from .projection import GP_INPUTS, build_forward_model, prepare_forward_model


def _frozen(values, backend):
    if backend.name == "jax":
        return backend.xp.asarray(values)
    array = np.array(values, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PreparedLikelihood:
    """Data vector, covariance, priors and support of the baseline."""

    names: tuple[str, ...]
    lower: object
    upper: object
    gauss_mean: object
    gauss_sigma: object
    data_keys: tuple[str, ...]
    data: object
    inverse_cov: object
    cholesky: object
    hull_matrix: object
    hull_offset: object
    hull_tol: float
    hull_reject: bool
    min_log_like: float
    safe_inputs: dict
    forward: object
    hull_params: tuple = GP_INPUTS  # inputs of the hull columns (+ kF_filt_Mpc with a sampled filtering scale)
    # analytic marginalization of R_coeff (YAML analytic_marg): names and Gaussian prior widths of the
    # marginalized coefficients, None otherwise (weights in forward.observation.marg_weights)
    marg_names: tuple = ()
    marg_sigma: object = None


def data_covariance(like):
    """Data-set order, covariance and inverse of the one Gaussian over every data set.

    Several data sets: the joint covariance (``like.joint_keys``, DESI x hires
    cross blocks included). One data set (DESI DR1 alone): its full covariance,
    as the NumPy likelihood uses it.
    """
    keys = tuple(like.Rebin_data.zs)
    joint = tuple(getattr(like, "joint_keys", None) or ())
    if joint:
        if set(joint) != set(keys):
            raise ValueError("the prepared likelihood expects one joint covariance over every data set")
        return (joint, np.asarray(like.joint_cov_P1D_kms, dtype=float),
                np.asarray(like.joint_icov_P1D_kms, dtype=float))
    if len(keys) != 1:
        raise ValueError("the prepared likelihood expects one joint covariance over every data set")
    key = keys[0]
    return (keys, np.asarray(like.full_cov_P1D_kms[key], dtype=float),
            np.asarray(like.full_icov_P1D_kms[key], dtype=float))


def prepare_likelihood(like, backend: Backend):
    """Freeze the full baseline log density of a built ``Likelihood``."""
    theory = like.theory
    if like.covariance_method != "inverse":
        raise ValueError("the prepared likelihood reproduces covariance_method: inverse")
    if like.include_logdet:
        raise ValueError("the prepared likelihood reproduces include_logdet: false")
    marg_names = tuple(getattr(like, "marg_names", None) or ())
    if marg_names and any(not name.startswith("R_coeff_") for name in marg_names):
        raise ValueError("analytic marginalization is supported for R_coeff only")
    if theory.star_priors is not None:
        raise ValueError("star priors are not supported")
    joint, covariance, inverse = data_covariance(like)
    names = tuple(like.free_params)
    lower = np.array([like.free_params[n]["min_value"] for n in names], dtype=float)
    upper = np.array([like.free_params[n]["max_value"] for n in names], dtype=float)
    if like.Gauss_priors is None:
        gauss_mean = gauss_sigma = None
    else:
        gauss_mean = np.asarray(like.Gauss_priors_mean, dtype=float)
        gauss_sigma = np.asarray(like.Gauss_priors, dtype=float)
    data = np.concatenate([np.asarray(like.data[key].full_P1D_kms, dtype=float) for key in joint])
    # independent check: Cholesky factor of the covariance itself
    # (lower triangle, as cho_factor(lower=True) in the NumPy likelihood)
    cholesky = np.linalg.cholesky(covariance)

    # hull: every pairwise projection as rows of one (n_faces, n_inputs) matrix
    domain = theory.training_domain
    use_hull = bool(theory.use_hull)
    params = list(domain.hull.params) if use_hull else list(GP_INPUTS)
    if use_hull and params not in (list(GP_INPUTS), list(GP_INPUTS) + ["kF_filt_Mpc"],
                                    list(GP_INPUTS) + ["u0_eV_per_mp"]):
        raise ValueError(f"unexpected hull inputs {params}")
    rows, offsets = [], []
    if use_hull:
        for projection in domain.hull.hulls:
            for (a0, a1), b in zip(projection.eq, projection.equations[:, -1]):
                row = np.zeros(len(params))
                row[projection.dim0], row[projection.dim1] = a0, a1
                rows.append(row)
                offsets.append(b)
        tol = float(domain.hull.tol)
        reject = bool(domain.reject)
    else:
        rows, offsets, tol, reject = [np.zeros(len(params))], [-1.0], 0.0, False

    forward_prepared = prepare_forward_model(like, backend)
    # safe GP inputs for rejected rows: those of the stored parameter values
    numpy_backend = Backend("numpy", np)
    numpy_forward = build_forward_model(prepare_forward_model(like, numpy_backend, reference=False),
                                        numpy_backend)
    theta0 = np.array([like.free_params[n]["value"] for n in names], dtype=float)
    inputs0 = numpy_forward(theta0)["emulator_inputs"]
    safe = {name: _frozen(np.asarray(inputs0[name])[0], backend) for name in forward_prepared.projection.gp_inputs}

    return PreparedLikelihood(
        names, _frozen(lower, backend), _frozen(upper, backend),
        None if gauss_mean is None else _frozen(gauss_mean, backend),
        None if gauss_sigma is None else _frozen(gauss_sigma, backend),
        joint, _frozen(data, backend), _frozen(inverse, backend), _frozen(cholesky, backend),
        _frozen(np.array(rows), backend), _frozen(np.array(offsets), backend), tol, reject,
        float(like.min_log_like), safe, forward_prepared, tuple(params),
        marg_names, _frozen(np.asarray(like.marg_sigma, dtype=float), backend) if marg_names else None,
    )


def build_log_density(prepared: PreparedLikelihood, backend: Backend):
    """Bind the pure log density and its diagnostics.

    Returns
    -------
    evaluate : callable
        ``theta -> dict`` for physical ``theta`` ``(n_batch, n_free)`` or
        ``(n_free,)`` (batch of one): ``chi2``, ``log_like``, ``log_prior``,
        ``support`` and its parts (``in_bounds``, ``inputs_admissible``,
        ``in_hull``, ``p1d_valid``, ``finite``), ``log_density`` (strict),
        ``legacy_log_posterior`` (floored), ``residual``,
        ``whitened_residual`` (``L^-1 r`` from the Cholesky factor, so
        ``sum w**2`` is an independent chi2), ``blob`` (star parameters of
        every row) and ``legacy_blob`` (NaN outside the flat bounds, as the
        NumPy batch posterior).
    cube_to_physical : callable
        ``u -> lower + (upper - lower) u``.
    """
    xp = backend.xp
    forward = build_forward_model(prepared.forward, backend, safe_inputs=prepared.safe_inputs)
    width = prepared.upper - prepared.lower

    def cube_to_physical(u):
        return prepared.lower + width * xp.asarray(u)

    def evaluate(theta):
        theta = xp.atleast_2d(xp.asarray(theta))
        in_bounds = xp.all((theta >= prepared.lower) & (theta <= prepared.upper), axis=-1)
        out = forward(theta)
        inputs = out["emulator_inputs"]
        admissible = out["inputs_admissible"]
        points = xp.stack([xp.where(xp.isfinite(inputs[name]), inputs[name], 0.0)
                           for name in prepared.hull_params], axis=-1)  # (n, n_z, n_hull): hull inputs
        faces = points @ prepared.hull_matrix.T + prepared.hull_offset
        inside = xp.all(faces <= prepared.hull_tol, axis=(1, 2))
        in_hull = inside if prepared.hull_reject else xp.ones_like(inside)
        model = xp.concatenate([xp.concatenate(out["binned"][key], axis=1)
                                for key in prepared.data_keys], axis=1)
        residual = prepared.data[None, :] - model
        chi2 = xp.sum((residual @ prepared.inverse_cov) * residual, axis=1)
        marg = {}
        if prepared.marg_sigma is not None:
            # P = b + T a, a ~ N(0, S): F = T C^-1 T' + S^-1, g = T C^-1 (d - b),
            # -2 ln L_marg = chi2(a = 0) - g' F^-1 g + ln det F (+ const); T depends on the other parameters
            weights = prepared.forward.observation.marg_weights  # (n_marg, n_fine)
            templates = out["binned_resolution_templates"]
            n_batch, m = theta.shape[0], prepared.marg_sigma.shape[0]
            blocks = []
            for key in prepared.data_keys:
                for iz, row in enumerate(out["binned"][key]):
                    if key in templates:
                        blocks.append(weights[None, :, iz, None] * templates[key][iz][:, None, :])
                    else:
                        blocks.append(xp.zeros((n_batch, m, row.shape[1])))
            T = xp.concatenate(blocks, axis=2)  # (n, n_marg, n_data)
            TW = T @ prepared.inverse_cov
            F = TW @ xp.swapaxes(T, 1, 2) + xp.diag(1.0 / prepared.marg_sigma**2)[None]
            g = xp.einsum("nmk,nk->nm", TW, residual)
            best = xp.linalg.solve(F, g[..., None])[..., 0]
            _, logdet = xp.linalg.slogdet(F)
            chi2_at_zero = chi2
            residual = residual - xp.einsum("nmk,nm->nk", T, best)
            # data chi2 at the conditional best fit (comparable with the sampled likelihood) and the
            # profile objective chi2(0) - g' F^-1 g (= data chi2 + prior term at the best fit)
            chi2_profile = xp.sum((residual @ prepared.inverse_cov) * residual, axis=1)
            objective_profile = chi2_at_zero - xp.sum(g * best, axis=1)
            chi2 = objective_profile + logdet
            marg = {"chi2_profile": chi2_profile, "objective_profile": objective_profile, "marg_best": best,
                    "marg_logdet": logdet, "chi2_at_zero": chi2_at_zero}
        log_like = -0.5 * chi2
        if prepared.gauss_mean is None:
            log_prior = xp.zeros_like(chi2)
        else:
            log_prior = -xp.sum((prepared.gauss_mean - theta) ** 2 / (2 * prepared.gauss_sigma**2), axis=1)
        finite = xp.isfinite(chi2)
        support = in_bounds & admissible & in_hull & out["p1d_valid"] & finite
        safe_like = xp.where(support, log_like, 0.0)
        log_density = xp.where(support, safe_like + log_prior, -xp.inf)
        legacy = xp.where(support, xp.maximum(safe_like, prepared.min_log_like) + log_prior,
                          prepared.min_log_like)
        whitened = _solve_lower(prepared.cholesky, residual, xp)
        return {
            "chi2": chi2, "log_like": log_like, "log_prior": log_prior,
            "log_density": log_density, "legacy_log_posterior": legacy,
            "support": support, "in_bounds": in_bounds, "inputs_admissible": admissible,
            "in_hull": inside, "p1d_valid": out["p1d_valid"], "finite": finite,
            "residual": residual, "whitened_residual": whitened, "blob": out["blob"],
            # Likelihood.log_prob_and_blobs_batch: NaN placeholders out of bounds
            "legacy_blob": {name: xp.where(in_bounds, value, xp.nan) for name, value in out["blob"].items()},
            "binned": out["binned"], "emulator_inputs": inputs, **marg,
        }

    return evaluate, cube_to_physical


def _solve_lower(lower, residual, xp):
    """Rows of ``L^-1 r`` for the lower Cholesky factor ``L``."""
    if xp is np:
        from scipy.linalg import solve_triangular

        return solve_triangular(lower, residual.T, lower=True, check_finite=False).T
    from jax.scipy.linalg import solve_triangular

    return solve_triangular(lower, residual.T, lower=True).T


def build_scalar_functions(prepared: PreparedLikelihood, backend: Backend):
    """Scalar strict densities for samplers and optimizers.

    Returns ``(log_density_physical, log_density_cube, residual_whitened)``:
    the strict log density of one physical point, of one unit-cube point and
    the covariance-whitened residual ``L^-1 (data - model)`` of one physical
    point (``chi2 = sum r**2``; the least-squares residual of the NumPy
    minimizer uses the same chi2).
    """
    evaluate, cube_to_physical = build_log_density(prepared, backend)

    def log_density_physical(theta):
        return evaluate(theta)["log_density"][0]

    def log_density_cube(u):
        return evaluate(cube_to_physical(u))["log_density"][0]

    def whitened_residual(theta):
        return evaluate(theta)["whitened_residual"][0]

    return log_density_physical, log_density_cube, whitened_residual
