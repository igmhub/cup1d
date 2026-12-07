How the likelihood is evaluated
===============================

This page follows the native cup1d likelihood from the YAML file to the
number returned to the minimizer or the sampler: what is built once, what is
called at every evaluation, with which array shapes, and which YAML key
controls every modelling and numerical choice. The Cobaya route of
lya_interface evaluates the same forward model and observation model; its
differences are listed in lya_interface's ``docs/likelihood_evaluation.rst``.
The emulators themselves are described in the LaCE documentation (section
"What LaCE provides to the cup1d likelihood" of its emulator page) and the
ForestFlow documentation (section "What ForestFlow provides to the cup1d
likelihood" of its workflow page).

Notation: :math:`M(z) = H(z)/(1+z)` in km/s/Mpc converts wavenumbers,
``k_iMpc = M k_ikms``, and the P1D, ``P1D_kms = M P1D_Mpc``
(:mod:`cup1d.conventions`). YAML keys are written ``section.key``; every key
named here is in ``configs/cm2026/cm2026_defaults.yaml`` with a comment.


Overview
--------

Built once, by ``Analysis(args)``:

.. code-block:: text

   YAML file
     -> Args.from_yaml                      defaults + overlay + derived nodes
   Analysis.__init__                        cup1d/inference/analysis.py
     -> warn_ineffective_options(args)      options with no effect, warned once
     -> set_emulator(emulator_label, projection)            -> Emulator
     -> set_free_likelihood_parameters(args)                -> names, in order
     -> set_p1d(args, data_label)   per data set            -> data
     -> set_theory(args, emulator, free_parameters, zs)     -> Theory
          IGM, Contaminants, Systematics, set_fid_cosmo (CAMB once),
          training hull, cosmological priors
     -> Likelihood(data, theory, ...)
          Rebinning, check_emulator_k_range, set_icov, free parameters,
          Gaussian priors, blinding, initial conditions
     -> Fitter(like, ...)                   unit cube, minimizer, emcee

Called at every evaluation of a batch of points (one point is a batch of
one):

.. code-block:: text

   Fitter.log_prob_and_blobs_batch(cube)              cube: (n_batch, n_dim)
     parameters_from_sampling_points                  -> {name: (n_batch,)}
     Likelihood.log_prob_and_blobs_batch(columns)
       flat prior bounds                              -> in_bounds (n_batch,)
       predict_batch(columns)
         _emulator_inputs_per_dataset
           Theory.get_emulator_calls(z_union)
             get_cosmology (per point)                RescaledCosmology
             get_linP_Mpc_params_for_cosmologies      Delta2_p, n_p, alpha_p
             emulator_inputs(...)                     mF, gamma, sigT_Mpc, kF_Mpc
             get_blob (per point)                     Delta2_star, n_star
         _admissible_rows -> Theory.is_admissible     star priors, hull
         _emulator_p1d_per_dataset
           Theory.emulate_p1d_Mpc_rows
             Emulator.p1d_Mpc                         one call, union grid
         per group of data sets:
           Theory.get_p1d_kms
             P1D_Mpc * M, interpolate_p1d             emulator grid -> fine grid
             apply_observation_model                  metals, HCD, IC, resolution
           Rebinning.rebinning                        fine grid -> data bins
       log_like_rows(predictions)                     chi2 per row
       + Gaussian priors, floor min_log_like
     -> [(log_post, Delta2_star, n_star[, alpha_star]) per point]

The scalar entry points (``Fitter.log_prob``, ``Fitter.minus_log_prob``,
``Likelihood.compute_log_prob``, ``Likelihood.get_chi2``) build a batch of
one and go through the same ``predict_batch`` and ``log_like_rows``; there is
no separate scalar implementation.


Setup
-----

Configuration: ``Args``
~~~~~~~~~~~~~~~~~~~~~~~

:meth:`cup1d.configuration.args.Args.from_yaml` builds the configuration in
three steps:

1. **Defaults.** ``configs/cm2026/cm2026_defaults.yaml``
   (``configs/cm2026/cm2026_synth_defaults.yaml`` with ``synthetic=True``)
   is read by :func:`cup1d.configuration.cm2026.make_cm2026_defaults`. It
   holds every option, including the modelling tables of each nuisance
   section (``flat_priors``, ``fiducial_values``, ``fixed_values``,
   ``const_otype_defaults``) and the cosmological prior limits
   (``cosmo_priors``).
2. **Overlay.** The user's YAML (sparse) is merged recursively on top
   (:func:`cup1d.configuration.loader.apply_overrides`; unknown keys are
   reported). :meth:`~cup1d.configuration.args.Args.from_variation` first
   overlays ``configs/cm2026/cm2026_base.yaml`` and then the variation.
3. **Derived nodes.**
   :func:`cup1d.configuration.cm2026.update_cm2026_derived` fills what is
   computed from other keys, unless the YAML sets it explicitly:

   * ``<section>.<family>_znodes`` for every family with ``n_<family> > 0``:
     ``np.geomspace(z_min, z_max, n)`` for the IGM and contaminant families,
     ``np.linspace(z_min, z_max, n)`` for the systematics, ``[z_star]`` when
     ``n = 1``;
   * ``cov_factor.z = np.arange(z_min, z_max + zbin_width/2, zbin_width)``,
     and each ``cov_factor.val_*`` expanded to one value per entry;
   * ``out_folder`` (fallback only:
     ``<path_out>/<data_label>/<name_variation or fit_type>/<emulator_label>``).

``Args.__init__`` then derives the training archive from ``emulator_label``,
the nuisance families from the ``n_<family>`` keys of ``fid_cont`` and
``fid_syst`` (in YAML order), the fiducial value of every family (its
``fiducial_values`` entry when it has free nodes, its ``fixed_values`` entry
otherwise, ``const_otype_defaults`` for families with ``otype: const``), and
the contaminant flat priors (lower bound of the logarithmic metal and HCD
amplitudes set by ``cont_log_amp_min`` when given; bounds widened to contain
the fiducial value).

The resolved settings are frozen: :meth:`~cup1d.configuration.args.Args.to_config`
returns every setting as a plain mapping (machine paths excluded),
:meth:`~cup1d.configuration.args.Args.config_fingerprint` its SHA-256 hash.
Saved fit results store ``to_config()``, and
:meth:`cup1d.inference.analysis.Analysis.from_results` rebuilds the analysis
from it (warning if the YAML now resolves to other settings). The Cobaya
configurations generated by lya_interface store the fingerprint and stop if
the native YAML or the defaults changed since generation.

``Analysis`` first calls
:func:`cup1d.configuration.checks.warn_ineffective_options`: an option set to a
non-default value that the selected data or emulator ignores (e.g.
``projection`` with ``lace_mpg``, ``vary_alphas`` with an MPG emulator,
``kaiser_damping`` without the Kaiser metal model) is reported once, on MPI
rank 0.

The free parameters are listed by
:func:`cup1d.likelihood.parameters.set_free_likelihood_parameters`, in this
order: ``As``, ``ns`` (and ``nrun`` with ``vary_alphas: true`` and a Nyx
emulator; none with ``fix_cosmo: true``), then ``<family>_<i>`` for
``i < n_<family>`` for the IGM families (``igm_params``), the contaminant
families and the systematics families.

Data
~~~~

:func:`cup1d.p1ds.factory.set_p1d` builds one data object per entry of
``data_label``. For DESI DR1 (``DESIY1_*``,
:class:`cup1d.p1ds.observations.data_DESIY1.P1D_DESIY1`):

* The measurement file is the standard file of the label, or ``p1d_fname``;
  the covariance and systematics come from the same file or from
  ``p1d_cov_fname``.
* Statistical covariance from the ``COVARIANCE_STAT`` extension; systematic
  covariance built from the ``SYSTEMATICS`` extension by
  :func:`~cup1d.p1ds.observations.data_DESIY1.compute_cov`, with the
  correlation structure ``cov_syst_type`` (``fid``, ``red``, ``red_diag``,
  ``xred``). ``data_bias`` multiplies the P1D and all errors.
* A smooth P1D, used only to scale the emulator covariance, is fitted to the
  whole measurement before any cut
  (:func:`cup1d.p1ds.smooth_p1d.smooth_measurement`: penalized cubic spline in
  ``(ln k, ln P)`` per redshift with smoothing ``smooth_p1d.lam_factor``
  times the GCV optimum, ``smooth_p1d.n_iterations`` weight iterations, a
  running median of the smoothing over ``smooth_p1d.z_median_width``
  redshifts and the GCV grid ``smooth_p1d.gcv_grid`` /
  ``gcv_refine_half_width``; cached next to the measurement file, keyed by
  these settings).
* Scale cuts per redshift: positive, finite diagonal covariance below
  ``max_cov``; ``k > kmin_ikms``;
  ``k < min(kmax_nyquist_fraction * k_Nyq, kmax_ikms)`` with
  ``k_Nyq = pi / dv``, ``dv = c * 0.8 A / (lambda_Lya (1 + z))``. A null
  top-level ``kmin_ikms``/``kmax_ikms``/``kmax_nyquist_fraction`` takes the
  reader's entry of ``reader_scale_cuts`` (DESI DR1: ``kmin_ikms: 0.001``,
  ``kmax_ikms: null``, ``kmax_nyquist_fraction: 0.5``, ``max_cov: 1000``;
  resolved by :func:`cup1d.p1ds.factory.resolved_scale_cuts`). Redshifts
  outside ``[z_min, z_max]`` are dropped.

The data object holds, per redshift, ``k_ikms``, the bin edges
``k_ikms_min``/``k_ikms_max``, ``P1D_kms``, ``cov_P1D_kms`` (statistical
plus systematic), ``cov_stat_P1D_kms`` and ``P1Dsmooth_kms``; and the full
data vector over all redshifts (``full_P1D_kms``, ``full_cov_P1D_kms``,
``full_cov_stat_P1D_kms``) with the cross-redshift covariance. Other readers
apply the subset of ``kmin_ikms``/``kmax_ikms``/``kmax_nyquist_fraction``
listed in :data:`cup1d.p1ds.factory.SCALE_CUT_READERS` (with their
``reader_scale_cuts`` entry when null: Karacayli2024 ``kmax_nyquist_fraction``
0.5, Karacayli2022 ``kmax_ikms`` 0.1, Walther2018 ``kmax_ikms`` 1.0) and warn
once about the others. Synthetic labels
(``mpg_*``, ``nyx_*``, ``forecast_*``, ...) are generated by a ``true``
theory built from ``true_cosmo_label``, ``true_igm``, ``true_cont``,
``true_syst`` (synthetic defaults).

Emulator
~~~~~~~~

:func:`cup1d.emulator.factory.set_emulator` returns an
:class:`cup1d.emulator.factory.Emulator`, one batched interface to both
emulators:

``emulator_label: lace_mpg`` (``lace_nyx``)
   LaCE Gaussian process ``CH24_mpgcen_gpr`` (``CH24_nyxcen_gpr``), loaded
   with ``lace.emulator.emulator_manager.set_emulator``. It predicts the P1D
   in Mpc directly from its inputs. ``Emulator.batches`` is true: a batch of
   points is one GP call.
``emulator_label: forest_mpg_gp``
   ForestFlow Gaussian process (``forestflow.emulator.P1DEmulator``). It
   predicts the Arinyo P3D coefficients, which are combined with the linear
   power of each point's cosmology and projected to P1D with the quadrature
   built by :func:`cup1d.theory.projection.make_integrator` from the
   ``projection`` block (``rule: k_mu``: split Gauss--Legendre in ln k at
   fixed k_par with ``k_perp_min_iMpc``, ``k_perp_max_iMpc``,
   ``k_split_iMpc``, ``n_low``, ``n_high``; ``rule: k_perp``: ``n_k_perp``
   nodes in ln k_perp with ``method``). ``Emulator.batches`` is false.

The removed labels (``forest_mpg``, ``forest_mpg_cinn``, ...) raise: the
ForestFlow cINN is kept in ForestFlow only for its 2025 figures.

The emulator also defines:

* its inputs (``Emulator.emu_params``: ``Delta2_p``, ``n_p``, ``mF``,
  ``sigT_Mpc``, ``gamma``, ``kF_Mpc``; plus ``alpha_p`` for Nyx) and the
  pivot of the linear-power inputs, ``Emulator.kp_Mpc``;
* its redshift domain, ``Emulator.zmin`` (the bundle's, else 2.0, the lowest
  training snapshot) and ``Emulator.zmax`` (5.5 for the LaCE GP, 4.6 for
  ``forest_mpg_gp``). :func:`~cup1d.theory.factory.set_theory` calls
  ``Emulator.check_redshifts`` on the data redshifts and stops if one is
  outside;
* its k range, ``Emulator.kmin_iMpc`` and ``Emulator.kmax_iMpc`` (LaCE:
  ``kmin_Mpc`` 0.02 and ``kmax_Mpc`` 4.25; ForestFlow: ``kmax_1d_iMpc`` 6.0
  and no lower limit). :func:`cup1d.emulator.factory.check_emulator_k_range`
  (called by the likelihood, and by the Cobaya theory, at setup) converts
  the grids on which the emulator is evaluated
  (:func:`cup1d.likelihood.likelihood.evaluation_grids`: the fine grid, which
  reaches ``1 + k_rebin_margin`` times the last bin edge, or the
  ``n_k_emu`` grid spanning it) with the fiducial ``M(z)`` and stops if one
  exceeds ``kmax``; below ``kmin`` it warns once (MPI rank 0) that the
  emulator extrapolates (assumed valid on large scales);
* its covariance file,
  :func:`cup1d.likelihood.likelihood.emulator_covariance_path`:
  ``l1O_cov_<label>.npy`` (leave-one-out relative errors, ``zz_zk``,
  ``k_iMpc_zk``, ``cov_zk``) in ``LaCE/data/covariance`` or
  ``ForestFlow/data/covariance``.

Theory
~~~~~~

:func:`cup1d.theory.factory.set_theory` builds the fiducial
:class:`cup1d.theory.theory.Theory` from the configuration:

**IGM** (:class:`cup1d.models.igm.model_igm.IGM`, section ``fid_igm``).
Four histories, each a factor (or, for ``tau_eff`` with ``otype: exp``, the
logarithm of a factor) multiplying a reference history: ``tau_eff``
(reference ``label_mF``), ``sigT_kms`` and ``gamma`` (``label_T``),
``kF_kms`` (``label_kF``). Each has ``n_<family>`` free nodes interpolated
linearly in z (``<family>_ztype``, ``<family>_otype``; a ``pivot`` history is a
polynomial in ``ln((1+z)/(1+z_0))`` with ``z_0 = fid_igm.z_0``). Their flat priors are
built from the spread of the training simulations' histories about the
reference: amplitude bounds from the ``prior_percentile`` percentile of the
deviations widened by ``1 +- prior_margin``, slope bounds ``+-
prior_slope_factor`` times the slope reaching the central amplitude bound at
the highest redshift from ``prior_z_pivot``, all scaled by ``priors``; with
``tau_prior_rescalings: true`` the ``tau_eff`` bounds include the mean-flux
rescalings ``tau_training_rescalings`` of the emulator training set.

**Contaminants** (:class:`cup1d.models.contaminants.model_contaminants.Contaminants`,
section ``fid_cont``). Every family is a redshift history of the same kind,
with ``flat_priors``, ``fiducial_values`` and ``fixed_values`` from the
section.

* Silicon (``metal_model_type``): ``McDonald`` (CM2026 templates) uses a
  multiplicative SiIII/SiII model (:class:`~cup1d.models.contaminants.metals.si_mult.SiMult`:
  ``f_Lya_SiIII``, ``s_Lya_SiIII``, ``f_Lya_SiII``, ``s_Lya_SiII``,
  ``f_SiIIa_SiIII``, ``f_SiIIb_SiIII``) and an additive SiII--SiII model
  (:class:`~cup1d.models.contaminants.metals.si_add.SiAdd`:
  ``f_SiIIa_SiIIb``, ``s_SiIIa_SiIIb``); ``SiVid`` replaces the
  multiplicative part by Ma et al. (2025); ``Kaiser`` uses the additive
  line-of-sight Kaiser model
  (:class:`~cup1d.models.contaminants.metals.si_kaiser.SiKaiser`: ``b_*``,
  ``beta_*``, ``sig_*``, ``f_SiIIxSiII``, ``sig_SiIIxSiII``, with
  ``kaiser_dv_max_kms`` and ``kaiser_damping``), which needs metal moments
  from the projection and so ForestFlow.
* High-column-density absorbers (``hcd_model_type``): ``new_rogers``
  (Rogers et al. 2018 templates, ``HCD_damp1``--``HCD_damp4`` and
  ``HCD_const``, pivot ``hcd_z_0``) or ``BOSS`` (same pivot).
* Pivot-type metal histories use ``metal_z_0`` (default 3).
* ``ic_correction: true`` multiplies by the fitted Nyx initial-condition
  correction.

**Systematics** (:class:`cup1d.models.contaminants.model_systematics.Systematics`,
section ``fid_syst``). Resolution correction ``exp(x)`` (``R_form:
exponential``) or ``1 + x`` (``linear``), with
``x = 2 R_coeff R(z)^2 k^2`` and ``R(z)`` the velocity width of a 0.8 A
pixel; ``n_R_coeff`` nodes (pivot ``fid_syst.z_0`` for ``ztype: pivot``).
``syst_data_labels`` selects the data sets that receive it (null: all).

**Fiducial cosmology** (:meth:`~cup1d.theory.theory.Theory.set_fid_cosmo`).
``fid_cosmo_label`` names a LaCE cosmology
(:mod:`lace.cosmo.labeled_cosmologies`). CAMB runs once, in
``lace.cosmo.cosmology.Cosmology``. At the data redshifts and ``z_star`` the
theory stores the linear-power parameters at the emulator pivot
(``get_linP_Mpc_params(z, kp_Mpc)``), ``M(z)`` and the compressed parameters
:math:`\Delta^2_\star`, :math:`n_\star` at ``z_star`` and ``kp_kms``. For
ForestFlow, ``Emulator.set_cosmology`` gives ForestFlow the same fiducial
cosmology (no second CAMB run).

**Cosmological priors** (:meth:`~cup1d.theory.theory.Theory.set_cosmo_priors`).
The training simulations' :math:`\Delta^2_\star`, :math:`n_\star` are mapped
to ``As``, ``ns`` about the fiducial cosmology. The ``As``/``ns`` bounds are
their mean ``+- cosmo_prior_nsigma`` standard deviations (default 2), or,
with ``cosmo_prior_nsigma: null``, their range widened by
``cosmo_prior_expansion`` about its centre. ``nrun`` gets
``fiducial +- nrun_prior_half_width``. Any non-null entry of
``cosmo_priors`` replaces the derived bounds; ``ombh2``, ``omch2``, ``mnu``
and ``H0`` always come from it. Only ``As``, ``ns`` (and ``nrun``) can be
free today: the other entries become the flat prior of a parameter only when
it is made free (a free parameter with a null entry stops the setup), the same
bounds go to the Cobaya prior and to the admitted domain of the Cobaya theory
(:func:`cup1d.theory.theory.cosmology_domain`), and a non-default entry for a
fixed parameter is reported as having no effect. ``use_star_priors`` optionally bounds
:math:`\Delta^2_\star`, :math:`n_\star`, :math:`\alpha_\star`.

**Training hull** (:class:`cup1d.emulator.hull.TrainingDomain`, ``use_hull``;
the same class serves the Cobaya theory). The
emulator inputs of the training simulations (``Delta2_p``, ``n_p``, ``mF``,
``sigT_Mpc``, ``gamma``, ``kF_Mpc``; ``alpha_p`` too for Nyx) define one
convex hull in every pair of inputs, expanded about the training mean by
``1 + hull_margin``. ``hull_extend`` (e.g. ``{n_p: 0.08, Delta2_p: 0.2}``)
first adds copies of the training points shifted along those inputs
(``Delta2_p`` relatively), which enlarges the hull along them without losing
its redshift correlations; the ``As``/``ns`` priors are widened to cover it.
A point is inside when the inputs at every data
redshift are inside every pairwise hull. Every checked point is counted
(``Theory.hull_checks``, ``hull_rejections``). ``hull_reject: true`` rejects
points outside; ``false`` keeps them (the emulator extrapolates), warns once
and reports the fraction outside.

Likelihood
~~~~~~~~~~

:class:`cup1d.likelihood.likelihood.Likelihood` prepares, once:

**Rebinning** (:class:`cup1d.utils.rebinning.Rebinning`). The model is
averaged over each data bin. Per data set and redshift, a fine grid of
``k_rebin_factor`` points per data bin spans ``1 - k_rebin_margin`` (0.95)
times the first lower bin edge to ``1 + k_rebin_margin`` (1.05) times the last
upper edge; the weights are the overlap
of each fine cell with each bin, normalized per bin (``k_rebin_factor: 1``
is the identity). With ``n_k_emu`` set, the emulator is evaluated only on
``n_k_emu`` log-spaced points spanning the fine grid and interpolated to it.
With ``shared_k_grid: true`` and several data sets at the same redshifts
(e.g. DESI and a high-resolution sample), one fine grid per redshift serves
all of them (:func:`~cup1d.utils.rebinning.shared_fine_grid`); they form one
group in ``Rebinning.groups``.

**Covariance** (:meth:`~cup1d.likelihood.likelihood.Likelihood.set_icov`). For
every data set and redshift, with the ``cov_factor`` entry whose ``z`` is
closest to the data redshift:

.. code-block:: text

   C = val_full^2 [ val_stat^2 C_stat + val_syst^2 (C - C_stat)
                    + val_emu^2 (W C_emu W^T) * outer(P_smooth, P_smooth) ]

``C_emu`` is the relative leave-one-out emulator covariance of the covariance
file; ``W`` maps each data point to the emulator grid (linear interpolation
between the two bracketing emulator redshifts, nearest wavenumber at each,
data k converted with the fiducial ``M(z)``), so ``W C_emu W^T`` stays
positive semidefinite. ``emu_cov_type`` keeps the emulator term ``full``
(also across redshifts in the full data vector), ``block`` (within each
redshift) or ``diagonal``. The same construction is applied to the full data
vector when the data set has one. Each matrix is factorized once
(``cho_factor``) and inverted once; ``covariance_method`` (``inverse`` or
``cholesky``) selects which one the quadratic form uses.

**Parameters and priors.** :meth:`~cup1d.theory.theory.Theory.get_parameters`
returns every parameter with its flat prior bounds and fiducial value;
the likelihood keeps the free ones (``free_params``, in the order above). The
unit cube maps ``u in [0, 1]`` to ``min + u (max - min)``. Gaussian priors,
by precedence: ``prior_Gauss_rms`` times the flat-prior width of every
parameter; the ``Gauss_priors`` mapping ``{parameter: width}``; none. They
are centred on the fiducial values.

**Blobs, blinding, initial conditions.** The sampler blobs are
:math:`\Delta^2_\star` and :math:`n_\star` (:math:`\alpha_\star` too when
``nrun`` is free). Blinding offsets come from the data file (DESI DR1:
``BLINDING`` header) and are added only to stored :math:`\Delta^2_\star`,
:math:`n_\star`, :math:`\alpha_\star`, never to the likelihood. Initial
values are read from the first existing initial-condition file: the
variation's own, the baseline of the same data and emulator, then
``file_ic`` (in ``path_ic``).


One evaluation
--------------

Shapes: ``n_batch`` points, ``n_dim`` free parameters, ``n_z`` redshifts of
the union of the data sets, ``n_k`` wavenumbers. A single point is
``n_batch = 1``.

1. **Unit cube to physical values.**
   ``Fitter.parameters_from_sampling_points`` maps the ``(n_batch, n_dim)``
   cube to columns ``{name: (n_batch,)}``
   (:func:`cup1d.likelihood.parameter.values_from_cube_batch`).

2. **Flat priors.** ``Likelihood.log_prob_and_blobs_batch`` marks the rows
   inside every flat prior interval; the others get ``min_log_like``
   (YAML, ``-1e100``) and NaN blobs without further work.

3. **Cosmology and linear power, per point.**
   ``Theory.get_emulator_calls`` builds each point's cosmology with
   ``Theory.get_cosmology``: a LaCE ``RescaledCosmology`` (fiducial linear
   power times the change of the primordial spectrum, no CAMB call) when only
   ``As``, ``ns``, ``nrun`` change, a new CAMB run otherwise. LaCE then gives
   the emulator linear-power inputs at ``Emulator.kp_Mpc`` for every point
   and redshift (``Delta2_p``, ``n_p``, ``alpha_p``, each
   ``(n_batch, n_z)``), ``M(z)`` ``(n_batch, n_z)``, and the blobs
   :math:`\Delta^2_\star`, :math:`n_\star` at ``z_star``, ``kp_kms``
   ``(n_batch, n_blob)``.

4. **Emulator inputs from the IGM histories.**
   :func:`cup1d.theory.emulator_inputs.emulator_inputs` evaluates the
   histories for the whole batch: ``mF`` from ``tau_eff`` times the reference
   optical depth, ``gamma``, ``sigT_Mpc = sigT_kms / M`` and
   ``kF_Mpc = kF_kms * M``; every input ``(n_batch, n_z)``. The inputs are
   computed once at the union of the data redshifts and sliced for every data
   set.

5. **Physical inputs, star priors and training hull, before the emulator.**
   ``Likelihood._admissible_rows`` calls ``Theory.is_admissible`` for every
   row: physical emulator inputs
   (:func:`cup1d.theory.emulator_inputs.admissible_inputs`: finite,
   ``0 < mF < 1``, positive ``Delta2_p``, ``gamma``, ``sigT_Mpc``,
   ``kF_Mpc``), ``use_star_priors`` bounds, then the training hull
   (``use_hull``, ``hull_margin``, ``hull_reject``). Rejected rows get
   ``min_log_like``; only accepted rows go on. The Cobaya theory makes the
   same checks with the same functions.

6. **One emulator call on the union grid.**
   ``Likelihood._emulator_p1d_per_dataset`` concatenates, at every union
   redshift, the emulator grids of all data sets (the ``n_k_emu`` log grid,
   or the fine grid when ``n_k_emu`` is null; identical rows once), converts
   them to ``k_iMpc`` with each point's own ``M(z)`` and calls
   ``Theory.emulate_p1d_Mpc_rows`` once, on a zero-padded
   ``(n_batch, n_z, n_k)`` array. ``Emulator.p1d_Mpc`` flattens it to
   ``n_batch * n_z`` rows for the LaCE GP; ForestFlow evaluates the Arinyo
   coefficients for all rows and projects the P3D with the linear power of
   each point's cosmology. With the Kaiser metal model,
   ``Emulator.p1d_and_metal_moments_Mpc`` returns the P1D and the metal
   moments from one projection pass. The result is split back per data set.

7. **To velocity units and to the fine grid.** For every group of data sets
   (``Rebinning.groups``), ``Theory.get_p1d_kms`` multiplies by ``M(z)``
   (``P1D_kms = M P1D_Mpc``) and, with ``n_k_emu``, interpolates from the
   emulator grid to the fine grid with a cubic spline in ``(ln k, ln P)``
   (:func:`cup1d.theory.projection.interpolate_p1d`). An emulator P1D that is
   not finite and positive on its evaluation grid
   (:func:`cup1d.theory.projection.admissible_p1d`) becomes NaN and rejects
   the point.

8. **Observation model.**
   :func:`cup1d.models.observation.apply_observation_model`, on the fine
   grid, for the whole batch:

   .. code-block:: text

      P_obs = (C_HCD * C_mul_metals * IC_corr * P_Lya + C_add_metals) * C_res

   ``C_mul_metals``: multiplicative silicon terms (they depend on ``mF``);
   ``C_add_metals``: additive silicon terms (SiII--SiII, or the Kaiser
   model); ``C_HCD``: HCD templates; ``IC_corr``: Nyx initial-condition
   correction (1 unless ``ic_correction``); ``C_res``: resolution correction.
   For a group of data sets sharing a fine grid, the contaminated P1D is
   computed once without ``R_coeff`` and each data set applies its own
   resolution correction (:func:`~cup1d.models.observation.apply_resolution`,
   only for the data sets in ``syst_data_labels``).

9. **Rebinning.** ``Rebinning.rebinning`` averages the fine-grid prediction
   onto each data set's bins, ``P_data = W P_fine``, giving
   ``{data set: [(n_valid, n_k_data) per redshift]}``.

10. **Gaussian likelihood.**
    :meth:`~cup1d.likelihood.likelihood.Likelihood.log_like_rows` computes
    ``r^T C^-1 r`` for every row, with ``r = data - model``: on the full data
    vector with the full covariance when the data set has one (DESI DR1),
    otherwise redshift by redshift with the block covariances; summed over
    data sets. ``covariance_method: cholesky`` uses ``cho_solve`` with the
    Cholesky factor, ``inverse`` the stored inverse. The covariance is fixed,
    so ``ln det C`` is omitted by default (YAML ``include_logdet: false``, both
routes).

11. **Posterior and blobs.** ``log_post = max(-chi2/2, min_log_like) +
    log Gaussian prior``; a NaN likelihood (overflow, non-finite prediction
    before or after the observation model) becomes the floor. Each point returns ``(log_post, Delta2_star, n_star[,
    alpha_star])``.

A redshift mask (``zmask``) restricts the likelihood to exactly one redshift
and its covariance block (diagnostic fits only).


Minimizer and sampler
---------------------

**Minimizer** (``Analysis.run_minimizer`` on MPI rank 0,
:meth:`cup1d.inference.fitter.Fitter.run_minimizer`). The objective is
``Fitter.minus_log_prob`` of a unit-cube point (one point at a time). The
start is normally the initial-condition point. If its chi2 is not finite (a
start outside the training hull, e.g. the DR1 initial conditions with
``gamma`` above the training range at z = 2.2),
:meth:`~cup1d.inference.fitter.Fitter.admissible_start` bisects along the
segment towards the same point with the IGM coordinates at the centre of
their priors (then towards the cube centre) and starts at the closest
accepted point (``minimizer.n_bisect`` bisection steps, 20).
:func:`cup1d.inference.minimize.nelder_mead_restarts` runs bounded
Nelder--Mead in the cube repeatedly from the best point, until a run converges
or two runs improve ``-2 ln L`` by less than ``minimizer.chi2_tol`` (0.1;
``minimizer.neval`` = 1000 evaluations per run, ``minimizer.xatol`` = 1e-6,
at most ``minimizer.max_restarts`` runs, null: no limit). The same function
and the same YAML settings serve lya_interface. The fit
reports the parameters within 5% of a prior edge and whether the best fit is
inside the training hull. Errors
(:meth:`~cup1d.inference.fitter.Fitter.estimate_mle_errors`, also computed
when the result is saved) use the Gauss--Newton curvature
``sum J^T C^-1 J`` over the same covariance blocks as the likelihood
(:mod:`cup1d.inference.curvature`, finite differences of the rebinned
prediction, step ``errors.step`` = 1e-4 in the cube; ``errors.method``:
``gauss_newton``), plus the Gaussian priors and, with
``errors.flat_prior_curvature: true``, the flat priors as Gaussians of the
same variance (curvature 12 in cube units); they are propagated to
:math:`\Delta^2_\star`, :math:`n_\star`.

**Sampler** (``Analysis.run_sampler``,
:meth:`cup1d.inference.fitter.Fitter.run_sampler`). emcee with
``mcmc.n_walkers`` walkers per free parameter (at least ``2 n_dim + 1``),
``mcmc.n_burn_in`` burn-in and ``mcmc.n_steps`` retained steps, keeping one
step in ``mcmc.thin``. Walkers start around the best fit, drawn from a Gaussian with
``mcmc.init_scale`` (0.1) times its Gauss--Newton standard deviations
(covariance scaled by ``init_scale^2``) in the cube, or in a uniform ball of
width ``mcmc.init_rms`` (0.01) without that covariance. When
``Emulator.batches`` is true (LaCE), emcee evaluates all walkers of a step
with one call to ``Fitter.log_prob_and_blobs_batch``; with ForestFlow it
calls ``Fitter.log_prob_and_blobs`` per walker. With MPI and
``mcmc.mpi_ensemble: single``, rank 0 runs one ensemble and broadcasts each
batch of walkers; every rank evaluates its round-robin share and rank 0
gathers the results (``independent``: one ensemble per rank, with R-1
between ensembles). With ``mcmc.backend: true`` the chain is written to
``emcee_chain.h5`` as it runs; ``mcmc.resume: true`` continues an existing
file of the same shape. At the end the sampler reports the integrated
autocorrelation time (steps/tau should exceed 50), the acceptance fraction
and the fraction of evaluations outside the training hull; the best sampled
point replaces the minimizer's if its chi2 is lower; the blobs are blinded
before they are stored.


Choices and YAML keys
---------------------

Defaults are those of ``configs/cm2026/cm2026_defaults.yaml``.

.. list-table::
   :header-rows: 1
   :widths: 30 22 18 30

   * - Choice
     - YAML key
     - Default
     - Where in code
   * - Data sets
     - ``data_label``
     - ``[DESIY1_QMLE3]``
     - :func:`cup1d.p1ds.factory.set_p1d`
   * - Redshift range
     - ``z_min``, ``z_max``
     - 2.2, 4.2
     - data readers; node grids (``update_cm2026_derived``)
   * - Lower k cut (s/km)
     - ``kmin_ikms``
     - null (DESI: 1e-3)
     - readers in ``SCALE_CUT_READERS``
   * - Upper k cut (s/km)
     - ``kmax_ikms``
     - null (no extra cut)
     - readers in ``SCALE_CUT_READERS``
   * - Fraction of the Nyquist k kept
     - ``kmax_nyquist_fraction``
     - null (0.5)
     - ``data_DESIY1.read_from_file``, Karacayli2024
   * - Scale cuts of each reader when the keys above are null; DESI ``max_cov``
     - ``reader_scale_cuts.<reader>.*``
     - DESI: 0.001, null, 0.5, 1000; Karacayli2022 ``kmax_ikms`` 0.1; Walther2018 1.0
     - :func:`cup1d.p1ds.factory.resolved_scale_cuts`
   * - Smooth P1D of the emulator covariance
     - ``smooth_p1d.lam_factor``, ``n_iterations``, ``z_median_width``, ``gcv_grid``, ``gcv_refine_half_width``
     - 0.3, 4, 3, [-8, 2, 41], 0.25
     - :func:`cup1d.p1ds.smooth_p1d.smooth_measurement`
   * - Measurement and covariance files
     - ``p1d_fname``, ``p1d_cov_fname``
     - null (standard file)
     - ``data_DESIY1.read_from_file``
   * - Systematic covariance structure
     - ``cov_syst_type``
     - ``red``
     - ``data_DESIY1.compute_cov``
   * - Rescaling of the measured P1D
     - ``data_bias``
     - 1.0
     - ``data_DESIY1.read_from_file``
   * - Emulator
     - ``emulator_label``
     - ``lace_mpg``
     - :class:`cup1d.emulator.factory.Emulator`
   * - P3D-to-P1D quadrature (ForestFlow)
     - ``projection.*``
     - ``k_mu``, 1e-4--100/Mpc, split 0.4/Mpc, 32+32 nodes
     - :func:`cup1d.theory.projection.make_integrator`
   * - Fiducial cosmology
     - ``fid_cosmo_label``
     - ``Planck18_wonu``
     - :meth:`cup1d.theory.theory.Theory.set_fid_cosmo`
   * - Pivot of :math:`\Delta^2_\star`, :math:`n_\star`
     - ``z_star``, ``kp_kms``
     - 3, 0.009 s/km
     - ``Theory.get_star_params``
   * - Fixed cosmology / free running
     - ``fix_cosmo``, ``vary_alphas``
     - false, false
     - :func:`cup1d.likelihood.parameters.set_free_likelihood_parameters`
   * - ``As``, ``ns`` prior width
     - ``cosmo_prior_nsigma``, ``cosmo_prior_expansion``
     - 2.0, 1.25
     - ``Theory.set_cosmo_priors``
   * - ``nrun`` prior
     - ``nrun_prior_half_width``
     - 0.05
     - ``Theory.set_cosmo_priors``
   * - Explicit cosmological bounds
     - ``cosmo_priors.*``
     - ombh2, omch2, mnu, H0 set; As, ns, nrun null
     - ``Theory.set_cosmo_priors``
   * - Bounds on :math:`\Delta^2_\star`, :math:`n_\star`, :math:`\alpha_\star`
     - ``use_star_priors``
     - null
     - ``Theory.is_admissible``
   * - IGM free nodes, interpolation, output type
     - ``fid_igm.n_<family>``, ``<family>_ztype``, ``<family>_otype``
     - 4 nodes, ``interp_lin``, ``exp`` (tau_eff) / ``const``
     - :class:`cup1d.models.igm.model_igm.IGM`, :mod:`cup1d.models.history`
   * - IGM reference histories
     - ``fid_igm.label_mF``, ``label_T``, ``label_kF``
     - ``mpg_central``
     - ``IGM.get_igm``
   * - IGM priors from the training set
     - ``fid_igm.priors``, ``prior_percentile``, ``prior_margin``, ``prior_slope_factor``, ``prior_z_pivot``, ``tau_prior_rescalings``, ``tau_training_rescalings``
     - 1.0, 95, 0.05, 2, 3.0, false, 0.9--1.1
     - ``IGM.set_priors``
   * - Pivot redshift of pivot-type histories
     - ``fid_igm.z_0``, ``fid_cont.metal_z_0``, ``fid_cont.hcd_z_0``, ``fid_syst.z_0``
     - 3.0 each
     - :mod:`cup1d.models.history`
   * - IGM fiducial and null values
     - ``fid_igm.fiducial_values``, ``fixed_values``
     - 0 (tau_eff), 1 (others)
     - ``Args._set_fiducial_values``
   * - Silicon model
     - ``fid_cont.metal_model_type``
     - ``McDonald``
     - ``Contaminants.__init__``
   * - Kaiser model options
     - ``fid_cont.kaiser_dv_max_kms``, ``kaiser_damping``
     - 26000 km/s, ``gaussian``
     - :class:`~cup1d.models.contaminants.metals.si_kaiser.SiKaiser`
   * - HCD model and pivot
     - ``fid_cont.hcd_model_type``, ``hcd_z_0``
     - ``new_rogers``, 3.0
     - ``Contaminants.__init__``
   * - Contaminant nodes, priors, fiducial and null values
     - ``fid_cont.n_<family>``, ``flat_priors``, ``fiducial_values``, ``fixed_values``, ``const_otype_defaults``
     - 2 nodes for the CM2026 families, 0 for Kaiser
     - ``Args``, :class:`~cup1d.models.contaminants.base_contaminants.Contaminant`
   * - Lower bound of logarithmic amplitudes
     - ``cont_log_amp_min``
     - null
     - ``Args._set_contaminant_priors``
   * - Nyx IC correction
     - ``ic_correction``
     - false
     - ``model_contaminants.ref_nyx_ic_correction``
   * - Resolution correction
     - ``fid_syst.R_form``, ``n_R_coeff``, ``flat_priors``
     - ``exponential``, 11, ``[[-0.5, 0.5], [-0.1, 0.1]]``
     - :mod:`cup1d.models.contaminants.resolution`
   * - Data sets with resolution correction
     - ``syst_data_labels``
     - null (all)
     - :func:`cup1d.models.observation.dataset_nuisance`
   * - Training hull
     - ``use_hull``, ``hull_margin``, ``hull_reject``
     - true, 0.05, true
     - :class:`cup1d.emulator.hull.Hull`, ``Theory.is_admissible``
   * - Fine grid per data bin
     - ``k_rebin_factor``
     - 32
     - :class:`cup1d.utils.rebinning.Rebinning`
   * - Fine-grid extension beyond the first/last bin edges
     - ``k_rebin_margin``
     - 0.05
     - :class:`cup1d.utils.rebinning.Rebinning`, ``check_emulator_k_range``
   * - Emulator k points per redshift
     - ``n_k_emu``
     - 64
     - ``Rebinning``, ``interpolate_p1d``
   * - One fine grid for several data sets
     - ``shared_k_grid``
     - true
     - :func:`cup1d.utils.rebinning.shared_fine_grid`
   * - Covariance factors
     - ``cov_factor.val_stat``, ``val_syst``, ``val_emu``, ``val_full``; ``zbin_width``
     - 1.05, 1, 1, 1; 0.2
     - ``Likelihood.set_icov``
   * - Emulator covariance structure
     - ``emu_cov_type``
     - ``full``
     - ``Likelihood.set_icov``
   * - Quadratic form
     - ``covariance_method``
     - ``inverse``
     - ``Likelihood._chi2_rows``
   * - Covariance normalization ``ln det C``
     - ``include_logdet``
     - false
     - ``Likelihood.log_like_rows``, ``ExternalP1DLikelihood``
   * - Posterior floor of rejected points
     - ``min_log_like``
     - -1e100
     - :class:`cup1d.likelihood.likelihood.Likelihood`
   * - Gaussian priors
     - ``prior_Gauss_rms``, ``Gauss_priors``
     - null, null
     - ``Likelihood.set_Gauss_priors``
   * - Initial conditions
     - ``file_ic``, ``path_ic``, ``initial_sampling_values``
     - DR1 ``lace_mpg`` file, package ``data/ics``, ``{}``
     - :mod:`cup1d.utils.ic_files`, ``scripts/data/data_sampler.py``
   * - Minimizer
     - ``minimizer.neval``, ``chi2_tol``, ``xatol``, ``max_restarts``, ``n_bisect``
     - 1000, 0.1, 1e-6, null, 20
     - ``Fitter.run_minimizer``, ``nelder_mead_restarts``, ``admissible_start``
   * - Local errors
     - ``errors.method``, ``step``, ``flat_prior_curvature``
     - ``gauss_newton``, 1e-4, true
     - ``Fitter.estimate_mle_errors``
   * - emcee
     - ``mcmc.n_walkers``, ``n_burn_in``, ``n_steps``, ``thin``, ``seed``, ``init_scale``, ``init_rms``
     - 10 per parameter, 1500, 2000, 20, null, 0.1, 0.01
     - ``Fitter.run_sampler``, ``Fitter.get_initial_walkers``
   * - MPI layout, checkpointing
     - ``mcmc.mpi_ensemble``, ``backend``, ``resume``, ``parallel``
     - ``single``, true, true, true
     - ``Fitter.run_sampler``
   * - Output folder
     - ``out_folder`` (``path_out``, ``name_variation``)
     - derived if null
     - ``update_cm2026_derived``, ``Fitter``
   * - H0 domain of the Cobaya theory
     - ``cobaya_H0_domain``
     - [65, 70]
     - lya_interface only (:func:`cup1d.theory.theory.cosmology_domain`)
   * - Cobaya CAMB settings and linear-power sampling
     - ``cobaya_camb_extra_args``, ``cobaya_snapshot_nodes``
     - matter power only, degenerate neutrinos (1 massive); 4096
     - lya_interface only (generator)


What stays in code
------------------

These are physics constants, fitted templates or numerical internals whose
change would change the model itself, not a configurable analysis choice:

* **Physics constants and atomic data** (:mod:`cup1d.constants`): speed of
  light, rest wavelengths of Lyman-alpha and the silicon lines, oscillator
  strengths, the 0.8 A DESI pixel (Nyquist cut and resolution correction).
* **Rogers et al. (2018) HCD templates** and the **Nyx initial-condition
  fit** (``ref_nyx_ic_correction``): published fits, switched on and off from
  the YAML (``hcd_model_type``, ``ic_correction``) but not edited there.
* **LaCE linear-power compression**: the power law fitted to the linear power
  over ``k/kp`` in ``[0.5, 2]`` (quadratic in ``ln k``), its species
  (baryons + CDM), and the redshift grid of the single CAMB run
  (``np.linspace(0, 10, 256)``). The Cobaya route evaluates CAMB at the exact
  redshifts instead (see lya_interface's page).
* **Hull algorithm internals** (:class:`cup1d.emulator.hull.Hull`): pairwise
  2D hulls, the inner hull (expanded by ``hull_margin - 0.01``) used to drop
  interior points, the tolerance ``1e-12``. Only ``use_hull``, ``hull_margin`` and
  ``hull_reject`` are analysis choices.
* **Physical admissibility of the emulator inputs** (``0 < mF < 1``,
  positive ``Delta2_p``, ``gamma``, ``sigT_Mpc``, ``kF_Mpc``) and a positive
  emulator P1D: definitions, not choices.
* **Interpolation**: cubic splines in ``(ln k, ln P)``
  (``interpolate_p1d``), linear interpolation of the emulator covariance in
  redshift.
* **Smooth P1D algorithm**: penalized cubic spline in ``(ln k, ln P)`` with
  GCV (its settings are YAML ``smooth_p1d``).
* **Blinding widths** (``cup1d.utils.blinding.set_blinding``), seeded from
  the data.
* **Inference internals**: the flat-prior curvature 12 (the variance of a
  uniform distribution, switched by ``errors.flat_prior_curvature``), the
  optional ``burn_in`` Latin-hypercube pre-search of ``Fitter.run_minimizer``
  (25 starts, spread 0.25; off on the DR1 path), the 5% threshold of the
  near-prior-edge report and the convergence diagnostics of emcee (reports
  only). The numerical settings that steer the inference are YAML keys
  (``min_log_like``, ``minimizer``, ``errors``, ``mcmc.init_scale``,
  ``mcmc.init_rms``); function arguments override them.
