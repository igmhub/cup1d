Plotting
========

Figures live in :mod:`cup1d.postprocessing`. Computation and drawing are kept
apart: functions that compute quantities return arrays, plotting functions
take them and return the figure. Nothing is shown or printed at import time,
and the plotters apply the house style
(:func:`cup1d.postprocessing.style.apply_house_style`).

Subpackages, by subject:

``p1d``
   P1D data against the model, residuals, standardized-error histograms,
   error budget and correlation matrix (:class:`~cup1d.postprocessing.p1d.bins.P1DPlotter`,
   :func:`~cup1d.postprocessing.p1d.plots.plot_p1d`).
``posterior``
   Figures of a posterior from any sampler:
   :class:`~cup1d.postprocessing.posterior.samples.PosteriorSamples` and
   :class:`~cup1d.postprocessing.posterior.plotter.PosteriorPlotter`.
``minimizer``
   Figures of a best fit:
   :class:`~cup1d.postprocessing.minimizer.plotter.MinimizerPlotter`, training
   hull.
``fit``
   Quantities derived from a point or a chain (IGM histories, contaminant
   scenarios).
``chains`` and ``tables``
   Products written next to a chain, external (Planck) chains, result tables.
``style``, ``labels``, ``io``, ``primitives``, ``literature``
   House style, label registry, saving, drawing primitives, external data.

Likelihood P1D plots
--------------------

Given an initialized ``analysis`` and a sampling point ``values`` (unit cube
or a mapping of physical values):

.. code-block:: python

   from cup1d.postprocessing.p1d import plot_p1d

   # k P1D / pi, one axis per data set
   fig = plot_p1d(analysis.like, values=values)

   # data/model, one panel per redshift bin, saved as PDF and PNG
   fig = plot_p1d(
       analysis.like, values=values, residuals=True, plot_panels=True,
       zmask=[2.4, 2.8], plot_fname="residuals",
   )

   # the same through the likelihood
   fig = analysis.like.plot_p1d(values, residuals=True, plot_panels=True)

``plot_p1d`` returns the figure. It prepares the bins with
:class:`~cup1d.postprocessing.p1d.bins.P1DPlotter` and draws them with
:func:`~cup1d.postprocessing.p1d.plots.plot_p1d_bins`, which dispatches to
``plot_p1d_spectra`` or ``plot_p1d_residuals``. To work with the numbers or
customise the figure, use the pieces directly:

.. code-block:: python

   from cup1d.postprocessing.p1d import (
       P1DPlotter, p1d_native_output, plot_p1d_residuals,
   )

   bins, chi2, dof = P1DPlotter(analysis.like).prepare(values, collapse=True)
   arrays = p1d_native_output(bins)   # z, k, data, model, error, chi2 per data set
   fig, axes = plot_p1d_residuals(bins)
   axes[0].set_title("My residuals")
   fig.savefig("residuals.pdf")

:class:`~cup1d.postprocessing.p1d.bins.P1DPlotter` evaluates points outside
the training hull as well (``allow_outside_hull=True``), so that a rejected
point can still be inspected; it raises if the star priors reject it.
``ylims`` accepts a single pair, one pair per visible axis, or one pair per
panel row.

``return_all=True`` and ``store_data=True`` are deprecated: they return
:func:`~cup1d.postprocessing.p1d.plots.p1d_native_output` and
:func:`~cup1d.postprocessing.p1d.plots.p1d_figure_data` of the bins instead
of the figure. ``show`` and ``print_ratio`` are ignored.

Uncertainty bands
-----------------

Pass ``rand_posterior`` with shape ``(n_samples, n_free_parameters)`` to plot
the pointwise standard deviation of posterior predictions. Pass ``n_perturb``
to draw realizations from the likelihood's full data covariance; set
``plot_realizations=False`` to disable them. ``return_covar=True`` raises
``NotImplementedError``: the likelihood does not expose a rebinned emulator
covariance per prediction.

For ``z_at_time=True``, supply one sampling point per selected redshift,
in data-set order with duplicate redshifts removed. This mode cannot be
combined with posterior samples. Redshift masks select original prediction
indices, and fit summaries count only selected data bins.

:func:`~cup1d.postprocessing.p1d.plots.plot_p1d_errors` draws histograms of
the standardized residuals against a unit Gaussian and returns the figure;
:func:`~cup1d.postprocessing.p1d.plots.p1d_standardized_residuals` returns
the arrays.

Best fits and posteriors
------------------------

.. code-block:: python

   from cup1d.postprocessing.minimizer import MinimizerPlotter
   from cup1d.postprocessing.posterior import PosteriorPlotter

   # minimizer_results.npy, or the chain_N folder holding it
   best = MinimizerPlotter.from_results("path/to/chain_N")
   best.plot_all()   # star parameters vs training simulations, best-fit P1D, IGM

   # a sampler run rebuilt with Analysis.from_results
   PosteriorPlotter.from_analysis(analysis).plot_all()

``PosteriorPlotter`` only needs weighted samples (and the static IGM and
contaminant models for the derived histories), so it also plots Cobaya chains
from lya_interface once they are wrapped in ``PosteriorSamples``.
