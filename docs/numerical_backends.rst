Numerical backend contract (T1)
===============================

The NumPy likelihood remains the default. ``cup1d.numerics.get_backend``
binds one array namespace to one evaluator; separate NumPy and JAX evaluators
can coexist in a process. JAX is an optional dependency (``cup1d[jax]``).
Importing or using the NumPy backend does not import JAX.

Set ``JAX_ENABLE_X64=1`` before starting Python when selecting JAX. The
factory rejects a JAX backend if float64 was not enabled before array setup.
It does not toggle a process-wide setting. JAX remains experimental until the
physical DR1+hires model and acceptance checks in T2–T10 are complete.

``values_from_named`` converts a public physical parameter mapping to a
float64 array in explicit parameter-name order. ``named_from_values``
reconstructs a scalar mapping outside a compiled call. ``JointGaussianPrepared``
is an immutable fixed-shape example of the array boundary: one concatenated
data vector, one full inverse covariance (including cross-dataset blocks),
ordered cube bounds, a model matrix, and optional Gaussian-prior arrays.
``build_joint_gaussian`` binds scalar and batch diagnostics and strict density
functions to a selected backend. Rejected cube points have ``-inf`` density;
the legacy public likelihood's finite rejection floor is handled outside this
numerical contract.

``validate_jax_baseline(args)`` rejects core options outside the intended
DR1+hires ``forest_mpg_gp`` target before JAX setup. It is a capability gate,
not an implementation of that model. The fixed arrays and backend contracts
are inputs for the physical kernels and likelihood integration in T2–T6.

T2 adds ``prepare_primordial`` and ``build_primordial_evaluator``. Preparation
reads the fiducial LaCE cosmology on the exact fixed k rows supplied by the
caller, plus the emulator and velocity-space compressed pivots. The evaluator
then changes only ``As`` and ``ns`` with LaCE's pure primordial formulas. Its
outputs are fixed-grid ``bc`` linear power, emulator ``Delta2_p``/``n_p``/
``alpha_p``, and fitter ``Delta2_star``/``n_star``/``alpha_star``. Pass the
ordered free-parameter names at setup so background or running parameters are
rejected instead of reaching a CAMB fallback during JAX evaluation.

T4 adds ``cup1d.numerics.observation``. ``prepare_observation(like, backend)``
reads the built likelihood's IGM, metal, HCD and resolution models once and
freezes every coefficient family on fixed redshift grids: ``interp_lin``
segments matching ``np.interp`` (clamped outside the nodes), pivot
polynomials evaluated with Horner's rule, single fixed coefficients, the
``exp``/``const``/``square`` output transforms and the fiducial IGM
histories. IGM histories are evaluated at the union of the data redshifts,
contaminants on the group's shared fine k grid. The metal (``si_mult_row``,
``si_add_row``), HCD (``hcd_rogers_row``) and resolution
(``resolution_correction``) formulas are module functions taking ``xp``; the
existing model classes call the same functions with NumPy, so there is one
implementation of each formula. ``build_observation_evaluator`` returns pure
functions of the ordered free-parameter array: IGM histories, contaminant
terms, the DESI-only resolution correction and the complete observation
model ``(C_HCD C_mul P + C_add) C_res`` applied per data set. Only the
McDonald metals, ``new_rogers`` HCD, no IC correction and one group sharing a
fine grid are accepted at setup.

T5 adds ``cup1d.numerics.projection``. ``prepare_forward_model(like,
backend)`` combines T2--T4 with the ForestFlow projection prepared on the
union emulator grid: the fixed ``M(z)``, the ``P1DIntegratorKMu`` nodes and
weights at ``k_iMpc = M k_ikms``, ForestFlow's cached fiducial linear power
on those nodes (multiplied by LaCE's analytic primordial ratio during
evaluation), the fiducial growth rate, the frozen GP state, one cubic-spline
operator per redshift (``spline_operator``: SciPy ``CubicSpline`` applied to
the identity, so ``exp(B @ ln P)`` is the ``(ln k, ln P)`` interpolation of
``interpolate_p1d``) and the rebinning matrices of ``Rebinning``.
``build_forward_model`` returns one pure function from the ordered parameter
array to emulator inputs, Arinyo coefficients, projected P1D, a per-point
``p1d_valid`` flag, fine and binned P1D per data set and the star blobs.
ForestFlow's ``arinyo_nonlinear_correction``, ``arinyo_p3d_terms`` and
``P1DIntegratorKMu.integrate(..., xp)`` are the shared kernels.

T6 adds ``cup1d.numerics.likelihood``. ``prepare_likelihood(like, backend)``
freezes the flat bounds, optional Gaussian priors, the data vector and joint
inverse covariance in ``like.joint_keys`` order (with the Cholesky factor of
the joint covariance for an independent chi2), the training hull as one
matrix of half-plane rows (every pairwise projection, ``hull.tol``) and safe
GP inputs for rejected rows. ``build_log_density`` returns a pure function of
physical parameters giving ``chi2``, ``log_like``, ``log_prior``, the support
and its parts, a strict ``log_density`` (``-inf`` outside the support) and
the ``legacy_log_posterior`` with the ``min_log_like`` floor of
``Likelihood.log_prob_and_blobs_batch`` (and ``legacy_blob``: NaN outside the
flat bounds). Hull counters remain a host-side NumPy feature.
``build_scalar_functions`` gives scalar physical/cube densities and the
whitened residual for optimizers and samplers.

T7 adds ``cup1d.numerics.minimize``. ``CompiledResiduals(like)`` compiles the
whitened residual of ``Likelihood.whitened_residuals`` (``W (data - model)``
with ``W.T W`` the joint inverse covariance, plus Gaussian-prior residuals)
and its forward-mode Jacobian in unit-cube coordinates in one JAX call,
cached on the last point so SciPy's separate ``fun``/``jac`` requests cost
one evaluation. Points outside the support return ``None`` (the minimizer's
wall). Setting ``fitter.compiled_residuals`` makes ``Fitter.run_minimizer``
pass that Jacobian to the existing bounded trust-region least squares
(instead of finite differences) and evaluate the Nelder-Mead check with the
compiled legacy log posterior; bounds, admissible starts, fixed coordinates,
the Nelder-Mead comparison and result saving are unchanged. A redshift mask
keeps the NumPy route. ``gauss_newton_hessian(fitter, compiled)`` gives the
Gauss-Newton curvature from the exact Jacobian with the blocks of
``Fitter._gauss_newton_hessian`` (``cup1d.inference.curvature.p1d_blocks``):
the joint covariance of the chi2, including the DESI x hires
cross-covariance (shared emulator error), for both backends. Before
2026-12-11 each data set was whitened with its own block, which ignored that
cross-covariance and underestimated the ``R_coeff`` errors by up to 16%.

``minimizer.method: lbfgsb`` (JAX backend only; ``minimizer.lbfgsb_maxiter``,
default 2000) runs SciPy's bounded L-BFGS-B on the same cost ``0.5 |r|^2``
with the reverse-mode gradient (``CompiledResiduals.cost_and_gradient``),
then the same Nelder-Mead check. A rejected point gets the least-squares wall
cost and a zero gradient. On the DR1 + hires baseline, from the 3 matched
starts of T7, L-BFGS-B stops 1.5-3.6 above the least-squares chi2 (projected
gradient 9-51: it stalls against the training-hull wall, with up to 461 of
1229 trial points rejected); with the Nelder-Mead check it reaches 785.28-785.49,
like least squares (785.32-785.47), but in 52-115 s against 21-41 s.
Least squares stays the default.

T8 adds ``cup1d.inference.numpyro_sampler`` (NumPyro NUTS, optional
``numpyro`` dependency). The model samples the free unit-cube coordinates
with ``Uniform(0, 1)`` priors and adds one factor: the strict log density of
T6 (``-inf`` outside the support, never the ``min_log_like`` floor).
NumPyro adds the logit Jacobian itself; the cube-to-physical Jacobian is
constant, so the target is the emcee target of ``Fitter.log_prob``. Fitted
square-root amplitudes are uniform in their own coordinate, as in emcee.
Fixed coordinates are put back before every evaluation. ``run_nuts`` takes
one admissible start per chain (checked), one PRNG key per chain split from
the seed, a dense mass matrix initialised from a cube covariance (e.g. the
inverse Gauss-Newton curvature) and reverse-mode gradients (27 ms per value
and gradient for the baseline, against 375 ms in forward mode), and returns
``(chain, draw)`` arrays of draws, potential energy (transformed space),
divergences, tree depth, acceptance and energy. ``LikelihoodNuts`` binds a
built likelihood and adds the ordinary cup1d log posterior, chi2 and star
blobs of every draw. ``summarize`` and ``gates`` give rank-normalized split
R-hat, bulk and tail ESS, MCSE, divergences, tree-depth saturation and
E-BFMI.

T9 wires the backends into the public API: ``numerical_backend`` (``numpy`` |
``jax``), ``sampler`` (``emcee`` | ``nuts``) and the ``nuts`` block of the
configuration (both defaults YAMLs, group "Inference"); omitted settings keep
NumPy and emcee. ``Analysis`` calls ``Fitter.set_numerical_backend`` and
dispatches ``run_sampler`` to emcee (NumPy or compiled JAX batch posterior)
or ``Fitter.run_nuts``. ``validate_jax_baseline`` accepts mocks on the same
measurements (``<mock>@DESIY1_QMLE3``). Results carry ``numerics`` metadata;
NUTS results add ``sampler``, ``chain_axes`` and ``nuts_fields.npz`` and are
restored by ``Fitter.restore_results``. Optional extras: ``cup1d[jax]``,
``cup1d[nuts]``. See ``docs/workflow.rst`` (Numerical backend and sampler).
