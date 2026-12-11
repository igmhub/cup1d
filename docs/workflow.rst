End-to-end workflow
===================

This guide starts from YAML, constructs the data, theory, and likelihood,
evaluates physical parameters, runs inference, and reloads the saved result.
For the component diagram and repeated evaluation loop, see
:doc:`architecture`.

1. Build the analysis
---------------------

.. code-block:: python

   from cup1d import Analysis, Args

   config = "configs/cm2026/cm2026_base.yaml"
   args = Args.from_yaml(config, verbose=False)
   analysis = Analysis(args)

``Args.from_yaml`` resolves data, emulator, parameters, priors, sampler
settings, and output paths. ``Analysis`` constructs
``analysis.data``, ``analysis.theory``, ``analysis.like``, and
``analysis.fitter``.

2. Inspect data and parameters
------------------------------

.. code-block:: python

   data_label = next(iter(analysis.data))
   data = analysis.data[data_label]
   print(data.z)
   print(data.k_ikms[0].shape)
   print(data.P1D_kms[0].shape)
   print(data.cov_P1D_kms[0].shape)

   for parameter in analysis.like.free_params.values():
       print(
           parameter["name"],
           parameter["value"],
           parameter["min_value"],
           parameter["max_value"],
       )

At each redshift, wavenumber and power have shape ``(Nk,)``, while the
covariance has shape ``(Nk, Nk)``. See :doc:`conventions`.

3. Evaluate the likelihood
--------------------------

Only the fitter converts between numerical unit-cube coordinates and physical
parameter dictionaries:

.. code-block:: python

   initial_cube = analysis.fitter.sampling_point_from_parameters()
   parameters = analysis.fitter.parameters_from_sampling_point(initial_cube)
   chi2 = analysis.like.get_chi2(parameters)
   P1D_by_dataset, extra = analysis.like.get_P1D_kms(parameters)
   print(chi2)

The theory predicts ``P1D_Mpc``, converts it to ``P1D_kms``, applies
contaminants and systematics, and returns predictions on the data grid.
``get_P1D_kms`` returns ``None`` for a point rejected by the training hull or
the star priors. :doc:`likelihood_evaluation` follows one evaluation step by
step.

4. Minimize and save
--------------------

.. code-block:: python

   analysis.run_minimizer(initial_cube, estimate_errors=False)
   print(analysis.fitter.mle)
   print(analysis.fitter.mle_chi2)

``estimate_errors=False`` prevents curvature estimation inside the
optimizer. ``analysis.run_minimizer`` then saves the result automatically;
if cosmological errors are absent at that save boundary,
``save_minimizer_results`` estimates them with Gauss--Newton.
``minimizer_results.npy`` records the fit state, the YAML path and the
complete resolved configuration (``Args.to_config()``), which
``Analysis.from_results`` uses to rebuild the analysis.

5. Sample and save
------------------

.. code-block:: python

   analysis.run_sampler()

``Analysis.run_minimizer`` runs bounded trust-region least squares on the
whitened residuals (``minimizer.method: least_squares``, the default) followed
by Nelder--Mead with restarts
(:func:`cup1d.inference.minimize.nelder_mead_restarts`) as a check. With
``numerical_backend: jax``, ``minimizer.method: lbfgsb`` replaces least
squares by bounded L-BFGS-B with exact gradients (slower and worse on the
baseline; see ``docs/numerical_backends.rst``). A starting point rejected by the training hull or the star priors is
first moved to the closest accepted point
(:meth:`cup1d.inference.fitter.Fitter.admissible_start`).

``Analysis.run_sampler`` runs emcee with ``mcmc.n_walkers`` walkers per free
parameter (at least ``2 ndim + 1``). With MPI and ``mcmc.mpi_ensemble:
single`` (the default) there is one ensemble: rank 0 runs emcee and scatters
each batch of walkers over all ranks, which evaluate their share and send
the results back; ``independent`` runs one ensemble per rank instead and
reports the Gelman--Rubin R-1 between them. With ``mcmc.backend: true`` (the
default) the chain is written to ``emcee_chain.h5`` as it runs, and a rerun
with ``mcmc.resume: true`` continues from the last stored step.

The likelihood is evaluated for a whole batch of walkers at once when the
emulator gains from it: ``vectorize`` defaults to
``analysis.like.theory.emulator.batches``, true for the LaCE GP (one GP call
for every walker and redshift) and false for ForestFlow (one linear power per
cosmology, so walkers are evaluated one at a time). Pass ``vectorize=True`` or
``False`` to override it; the posterior is the same.

Walkers start around the MLE unless ``pini`` is supplied, drawn from a
Gaussian with ``mcmc.init_scale`` (1) times the Gauss--Newton covariance of the
fit, with the spread of each parameter capped at ``mcmc.init_max_sigma``
(0.05 of its prior range, keeping the correlations), and redrawn until each
walker lies inside the ``mcmc.init_region_prob`` (68%) region of the posterior
about the best fit (2 Delta ln P below the chi2 quantile of ``ndim`` degrees of
freedom). Without the Gauss--Newton covariance they start in a ball of width
``mcmc.init_rms`` (0.01). The adaptive burn-in compares chunks of the first
half of the chain with the second half. One run at a time may write a chain
folder: ``scripts/data/data_sampler.py`` holds ``emcee_chain.lock`` while it
samples and refuses to start if a live job holds it. At the
end the sampler prints the integrated autocorrelation time (steps/tau should
exceed 50), the acceptance fraction and the fraction of points outside the
training hull. It writes ``chain.npy``, ``blobs.npy``, ``lnprob.npy``, and
``sampler_results.npy``. ``blobs.npy`` is a dense float array whose last
dimension follows ``analysis.fitter.blob_names`` (``Delta2_star``,
``n_star``, and ``alpha_star`` when ``nrun`` is free); legacy structured blob
arrays remain readable by the postprocessing compatibility helpers. The best
sampled point replaces the minimizer MLE only if its chi-squared is lower.

Numerical backend and sampler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Two independent options leave every scientific setting unchanged
(``configs/hires/hires_forestflow_jax.yaml`` and
``hires_forestflow_jax_nuts.yaml`` are the paired DR1 + hires examples):

- ``numerical_backend: numpy`` (default) or ``jax`` (``pip install
  cup1d[jax]``; DR1 + hires ``forest_mpg_gp`` configurations, mocks on the
  same measurements included, are accepted; others raise at setup). With
  ``jax`` the least-squares minimizer and the Gauss--Newton errors use exact
  Jacobians of the compiled likelihood, and emcee evaluates every batch of
  walkers with the compiled posterior (same values, floor and blobs as
  NumPy). A redshift mask always uses NumPy. ``data_sampler.py`` sets
  ``JAX_ENABLE_X64=1``.
- ``sampler: emcee`` (default) or ``nuts`` (``cup1d[nuts]``, needs ``jax``):
  NumPyro NUTS with the ``nuts`` settings (``num_warmup``, ``num_samples``,
  ``num_chains``, ``seed``, ``target_accept_prob``, ``max_tree_depth``,
  ``dense_mass``, ``chain_method``). Chains are independent and start at
  dispersed admissible points drawn as the emcee walkers; warmup draws are not
  stored. ``chain.npy`` / ``lnprob.npy`` / ``blobs.npy`` keep their layout
  with axes ``(draw, chain, ...)`` (``sampler_results.npy`` records
  ``sampler: nuts`` and ``chain_axes``), so the postprocessing reads them
  unchanged; ``lnprob`` is the ordinary cup1d log posterior, and the
  per-draw NUTS fields (potential energy, divergences, tree depth,
  acceptance, energy) are in ``nuts_fields.npz``. ``sampler_diagnostics``
  holds the rank-normalized R-hat, bulk and tail ESS, MCSE, divergences,
  tree-depth saturation and E-BFMI, and a warning lists the gates not met
  (R-hat < 1.01, ESS >= 400, no divergences). On the DR1 + hires baseline (and,
  less badly, on the mpg_central mock) the posterior lies against the
  training-hull wall and NUTS fails these gates
  (``scripts/validation/jax/T8_REPORT.md``, ``T10_REPORT.md``): use emcee
  (with ``jax``) there. ``scripts/validation/jax/compare_chain_errors.py``
  compares the posterior widths of a NUTS and an emcee chain.

Every result records ``numerics`` (backend, dtype, device, versions, config
fingerprint, sampler settings). Results saved before these options load as
NumPy / emcee products. When sampling from a saved minimizer result,
``data_sampler.py`` takes ``numerical_backend``, ``sampler`` and ``nuts``
from the current defaults and the run's YAML, as for ``mcmc``.

6. Reload and post-process
--------------------------

.. code-block:: python

   from pathlib import Path

   minimizer_file = (
       Path(analysis.fitter.save_directory) / "minimizer_results.npy"
   )
   restored = Analysis.from_results(minimizer_file)

   from cup1d.postprocessing.minimizer import MinimizerPlotter

   plotter = MinimizerPlotter(restored)
   fig = plotter.star_simulations()  # Gauss-Newton errors over the training set
   fig = plotter.best_fit_p1d()

``Analysis.from_results`` rebuilds the data/theory/likelihood graph from the
configuration frozen in the result (warning if the recorded YAML now resolves
to other settings; older results without it reload the YAML) and restores
fitter state. A sampler result also
restores its chain, blobs, and log probabilities.

Blinded compressed cosmological values remain blinded in inference state.
Unblind only for authorized presentation or comparison, as demonstrated in
``notebooks/tutorials/dr1.py``.

Use ``dr1.py`` for observations, ``forecast.py`` for forecasts,
``mock.py`` for simulations, and ``cobaya_likelihood.py`` for the
external likelihood. See :doc:`tutorials` for the full directory map.
