How cup1d works
===============

The :class:`cup1d.inference.analysis.Analysis` object assembles a complete
analysis from configuration, data, an emulator, and the physical models. It
then exposes the three objects most users interact with:

``analysis.data``
   One or more P1D measurements, including redshift and wavenumber grids,
   measured power, and covariance matrices.

``analysis.like``
   The likelihood that compares those measurements with predictions from
   ``analysis.theory``.

``analysis.fitter``
   The inference interface used by minimizers and samplers. It owns the
   conversion between optimizer coordinates and physical parameter
   dictionaries.

Package data flow
-----------------

The solid arrows below show construction or data flow. The dashed arrows are
the repeated evaluation loop used during minimization and sampling.

.. graphviz::

   digraph cup1d_architecture {
       graph [rankdir=LR, bgcolor="transparent", pad="0.2", nodesep="0.45", ranksep="0.65"];
       node [shape=box, style="rounded,filled", fillcolor="#eef4fb", color="#426b8a", fontname="sans-serif"];
       edge [color="#4d5963", fontname="sans-serif", fontsize=10];

       Args [label="Args / YAML\nconfiguration", fillcolor="#fff2cc"];
       Analysis [label="Analysis\norchestrator", fillcolor="#d9ead3"];
       Data [label="P1D data\nz, k, P1D, covariance"];
       Emulator [label="LaCE / ForestFlow\nemulator"];
       Theory [label="Theory\nP1D prediction"];
       Models [label="Physical models\nIGM + contaminants\n+ systematics"];
       Likelihood [label="Likelihood\nlog L + priors"];
       Fitter [label="Fitter\ncoordinate conversion\n+ inference state", fillcolor="#d9ead3"];
       Minimizer [label="Minimizer\nMLE"];
       Sampler [label="Sampler\nposterior chain"];
       Results [label="Saved results\nchains, MLE, covariance, blobs"];
       Post [label="Post-processing\nplots, tables, diagnostics", fillcolor="#eadcf8"];

       Args -> Analysis;
       Analysis -> Data [label="set_p1d"];
       Analysis -> Emulator [label="set_emulator"];
       Analysis -> Theory [label="set_theory"];
       Emulator -> Theory;
       Models -> Theory;
       Data -> Likelihood [label="measurements"];
       Theory -> Likelihood [label="prediction interface"];
       Analysis -> Likelihood [label="constructs"];
       Likelihood -> Fitter [label="constructs with"];
       Fitter -> Minimizer [label="unit-cube point"];
       Fitter -> Sampler [label="unit-cube point"];
       Minimizer -> Fitter [label="candidate point", style=dashed];
       Sampler -> Fitter [label="candidate point", style=dashed];
       Fitter -> Likelihood [label="physical parameter dict", style=dashed];
       Likelihood -> Theory [label="parameters + data grid", style=dashed];
       Theory -> Likelihood [label="model P1D + blobs", style=dashed];
       Likelihood -> Fitter [label="log posterior / chi2", style=dashed];
       Fitter -> Results;
       Results -> Post;
       Data -> Post;
       Theory -> Post;
   }

Construction phase
------------------

Creating ``Analysis(args)`` performs the following setup (MPI rank 0 builds
the emulator and the data and sends them to the other ranks):

1. :class:`cup1d.configuration.Args` resolves the YAML against the CM2026
   defaults: data labels, emulator, free parameters, priors, covariance
   factors, sampler and output settings.
2. :func:`cup1d.emulator.factory.set_emulator` loads the emulator behind the
   single :class:`cup1d.emulator.factory.Emulator` interface (LaCE GP
   ``lace_mpg`` or ForestFlow GP ``forest_mpg_gp``).
3. The P1D factory (:func:`cup1d.p1ds.factory.set_p1d`) loads observational
   or simulated measurements, with their scale cuts and covariance. For a
   forecast or mock, a separate ``true`` theory first generates the data.
4. :func:`cup1d.theory.factory.set_theory` builds the fiducial
   :class:`cup1d.theory.theory.Theory`: emulator, fiducial cosmology (one
   CAMB run), IGM, contaminant and resolution models, cosmological priors,
   and the training hull.
5. :class:`cup1d.likelihood.likelihood.Likelihood` receives the data and
   theory. It checks the k coverage of the emulator, builds the covariance
   (data plus emulator), the rebinning grids, the free parameters and their
   priors, and loads the initial conditions.
6. :class:`cup1d.inference.fitter.Fitter` receives the likelihood and manages
   minimization, sampling, best-fit results, chains, and local error estimates.

One likelihood evaluation
-------------------------

Inference algorithms work in a unit cube because parameters can have very
different physical scales. This normalization is confined to ``Fitter``; the
likelihood and theory receive physical values such as
``{"As": ..., "ns": ..., "tau_eff_0": ...}``. There is one forward model for
one point and for a batch: a single point is a batch of one, with every
parameter a column of shape ``(n_batch,)``.

For every trial point or batch:

1. ``Fitter.parameters_from_sampling_point`` (one point) or
   ``Fitter.parameters_from_sampling_points`` (a batch) converts unit-cube
   coordinates to physical values.
2. ``Likelihood.compute_log_prob`` (one point) or
   ``Likelihood.log_prob_and_blobs_batch`` checks the flat prior bounds and
   evaluates the Gaussian priors.
3. ``Likelihood.predict_batch`` computes the emulator inputs of every point
   once for all data sets, rejects points outside the training hull or the
   star priors before calling the emulator, calls the emulator once on the
   union of the data grids, applies contaminants and the resolution
   correction, and rebins onto the data bins.
4. ``Likelihood.log_like_rows`` compares the rebinned predictions with the
   data, using the full covariance of a data set when it has one and the
   per-redshift blocks otherwise.
5. The log posterior and the blobs (``Delta2_star``, ``n_star``, and
   ``alpha_star`` when ``nrun`` is free) are returned through ``Fitter`` to
   the minimizer or sampler. Rejected points get the floor ``min_log_like``.

:doc:`likelihood_evaluation` follows these steps in detail, with the shapes
and the YAML key behind every choice.

Minimization, sampling, and outputs
-----------------------------------

``analysis.run_minimizer`` calls ``Fitter.minus_log_prob`` one point at a
time from Nelder--Mead restarts and stores the maximum-likelihood point in
both unit-cube and physical form; Gauss--Newton errors are computed after the
fit (or when the result is saved).

``analysis.run_sampler`` starts emcee walkers around the MLE and evaluates
the same posterior. With the LaCE GP (``Emulator.batches`` true) emcee passes
all walkers of a step as one batch: the emulator inputs have shape
``(batch, redshift)``, the GP is called once on ``batch * redshift`` rows,
and the rebinning and the covariance contractions act on the leading batch
axis. With ForestFlow the walkers are evaluated one by one (one linear power
per cosmology). Under MPI, rank 0 runs one ensemble and scatters each batch
of walkers over the ranks. The cosmology is rescaled per point (LaCE
``RescaledCosmology``, inexpensive). The sampler stores unit-cube chains, log
posterior values, and blobs as a float array of shape ``(step, walker,
n_blob)`` in the order of ``analysis.fitter.blob_names``. Minimization and
sampling use the same priors and model evaluation; only the inference
algorithm differs.

Redshift-restricted diagnostic fits
-----------------------------------

``zmask`` is restricted to exactly one redshift in likelihood, minimizer, and
sampler calls. A restricted fit currently uses an individual redshift
covariance block, whereas the full covariance may retain correlations between
redshifts. A mask with multiple redshifts would silently lose those terms, so
it is rejected. Use ``zmask=None`` for a scientifically consistent joint
likelihood. P1D plotting may still select several redshifts, but evaluates
each displayed redshift separately for diagnostic chi-squared annotations; it
does not represent a joint masked likelihood.

The ``postprocessing`` package consumes these saved products to make P1D,
corner, IGM-history, contaminant, and cosmological-summary plots. Blinding is
applied to saved compressed cosmological results where configured, and
unblinding should occur only in the presentation or authorized analysis step.

Minimal entry point
-------------------

.. code-block:: python

   from cup1d import Analysis, Args

   args = Args.from_yaml("my_configuration.yaml")
   analysis = Analysis(args)

   initial = analysis.fitter.sampling_point_from_parameters()
   analysis.run_minimizer(initial)
   analysis.run_sampler()

The tutorials provide concrete versions of this workflow for observational
data, forecasts, and mocks; see :doc:`tutorials`.
