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
