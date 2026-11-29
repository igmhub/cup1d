API reference
=============

The modules are grouped in the order in which a likelihood evaluation uses
them; :doc:`likelihood_evaluation` explains how they fit together.

Configuration and analysis
--------------------------

.. autosummary::
   :toctree: generated

   cup1d.configuration.args
   cup1d.configuration.cm2026
   cup1d.configuration.loader
   cup1d.configuration.checks
   cup1d.constants
   cup1d.conventions
   cup1d.inference.analysis

Data
----

.. autosummary::
   :toctree: generated

   cup1d.p1ds.factory
   cup1d.p1ds.base_p1d_data
   cup1d.p1ds.smooth_p1d
   cup1d.p1ds.observations.data_DESIY1
   cup1d.p1ds.observations.data_Chabanier2019
   cup1d.p1ds.observations.data_Irsic2017
   cup1d.p1ds.observations.data_Karacayli2022
   cup1d.p1ds.observations.data_Karacayli2024
   cup1d.p1ds.observations.data_PD2013
   cup1d.p1ds.observations.data_Ravoux2023
   cup1d.p1ds.observations.data_Walther2018
   cup1d.p1ds.synthetic.base_p1d_mock
   cup1d.p1ds.synthetic.data_accel2
   cup1d.p1ds.synthetic.data_eBOSS_mock
   cup1d.p1ds.synthetic.data_gadget
   cup1d.p1ds.synthetic.data_nyx
   cup1d.p1ds.synthetic.forecast

Emulator
--------

.. autosummary::
   :toctree: generated

   cup1d.emulator.factory
   cup1d.emulator.archive
   cup1d.emulator.hull
   cup1d.emulator.utils_sims

Theory
------

.. autosummary::
   :toctree: generated

   cup1d.theory.factory
   cup1d.theory.theory
   cup1d.theory.cosmology
   cup1d.theory.linear_power
   cup1d.theory.emulator_inputs
   cup1d.theory.projection

Physical and nuisance models
----------------------------

.. autosummary::
   :toctree: generated

   cup1d.models.history
   cup1d.models.observation
   cup1d.models.igm.model_igm
   cup1d.models.igm.base_igm
   cup1d.models.igm.mean_flux_class
   cup1d.models.igm.thermal_class
   cup1d.models.igm.pressure_class
   cup1d.models.igm.literature
   cup1d.models.igm.mean_flux_measurements
   cup1d.models.contaminants.model_contaminants
   cup1d.models.contaminants.base_contaminants
   cup1d.models.contaminants.metals.si_mult
   cup1d.models.contaminants.metals.si_add
   cup1d.models.contaminants.metals.si_kaiser
   cup1d.models.contaminants.metals.si_vid_final
   cup1d.models.contaminants.HCD.hcd_model_rogers_class
   cup1d.models.contaminants.HCD.hcd_boss
   cup1d.models.contaminants.HCD.hcd_model_McDonald2005
   cup1d.models.contaminants.model_systematics
   cup1d.models.contaminants.resolution

Likelihood
----------

.. autosummary::
   :toctree: generated

   cup1d.likelihood.likelihood
   cup1d.likelihood.external
   cup1d.likelihood.parameter
   cup1d.likelihood.parameters
   cup1d.likelihood.marginal
   cup1d.utils.rebinning

Inference
---------

.. autosummary::
   :toctree: generated

   cup1d.inference.fitter
   cup1d.inference.minimize
   cup1d.inference.curvature
   cup1d.inference.compute_hessian
   cup1d.inference.initial_conditions

Post-processing
---------------

.. autosummary::
   :toctree: generated

   cup1d.postprocessing.style
   cup1d.postprocessing.labels
   cup1d.postprocessing.io
   cup1d.postprocessing.primitives
   cup1d.postprocessing.literature
   cup1d.postprocessing.p1d
   cup1d.postprocessing.p1d.bins
   cup1d.postprocessing.p1d.plots
   cup1d.postprocessing.p1d.data
   cup1d.postprocessing.p1d.covariance
   cup1d.postprocessing.posterior
   cup1d.postprocessing.posterior.samples
   cup1d.postprocessing.posterior.stats
   cup1d.postprocessing.posterior.star
   cup1d.postprocessing.posterior.parameters
   cup1d.postprocessing.posterior.histories
   cup1d.postprocessing.posterior.contaminants
   cup1d.postprocessing.posterior.p1d
   cup1d.postprocessing.posterior.plotter
   cup1d.postprocessing.minimizer
   cup1d.postprocessing.minimizer.plotter
   cup1d.postprocessing.minimizer.star
   cup1d.postprocessing.minimizer.hull
   cup1d.postprocessing.fit.igm
   cup1d.postprocessing.fit.illustrate
   cup1d.postprocessing.chains.products
   cup1d.postprocessing.chains.planck
   cup1d.postprocessing.tables.igm
   cup1d.postprocessing.tables.nuisance
   cup1d.postprocessing.tables.variations
   cup1d.postprocessing.emulator_priors
   cup1d.postprocessing.forestflow_priors
   cup1d.postprocessing.variation_plotter
   cup1d.postprocessing.power_ratios
   cup1d.postprocessing.star_contours
   cup1d.postprocessing.cosmo_scaling
   cup1d.postprocessing.historical_linear_power
   cup1d.postprocessing.importance_sampling
   cup1d.postprocessing.show_results

Utilities
---------

.. autosummary::
   :toctree: generated

   cup1d.utils.batch
   cup1d.utils.blinding
   cup1d.utils.ic_files
   cup1d.utils.otypes
   cup1d.utils.provenance
   cup1d.utils.utils
   cup1d.utils.various_dicts
   cup1d.utils.warn_once
