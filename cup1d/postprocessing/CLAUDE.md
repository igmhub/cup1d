# cup1d/postprocessing

Consumes saved results (`minimizer_results.npy`, `chain.npy`, `blobs.npy`, `lnprob.npy`, `sampler_results.npy`) or a live `Analysis`. Compute functions return arrays; plot functions take them and return the figure; nothing is shown or styled at import. Public names are lazy exports in `__init__.py`. User docs: `docs/plotting.rst`.

## Map
- `p1d/` data vs model: `bins.P1DPlotter` (`prepare(values)` evaluates the likelihood per bin, also outside the hull), `plots.plot_p1d` / `plot_p1d_bins` / `plot_p1d_spectra` / `plot_p1d_residuals` / `p1d_native_output` / `p1d_figure_data`; `covariance.py` error budget, correlation; `data.plot_p1d_data`. `Likelihood.plot_p1d` delegates here.
- `posterior/` any sampler: `samples.PosteriorSamples` (physical values + native names + weights; `from_cup1d_folder`, `star_from_cup1d_folder`, `star_from_gaussian`), `plotter.PosteriorPlotter` (`from_analysis`, `plot_all`, per-figure methods; `star_posterior` re-reads the star parameters from emcee_chain.h5 at ~500 steps per walker (smoother contours than the tau/2-thinned chain); `best_fit_minimizer` = best_fit_p1d + best_fit_residuals of the minimizer point, warns if a chain sample has lower chi2; needs the fitter from `from_analysis`), `star.py`, `histories.py` (IGM vs z), `arinyo.py` (`plot_arinyo_histories`, `arinyo_bands`: Arinyo coefficients vs z against the training range; `PosteriorPlotter.arinyo_histories(split=...)` from `derived.npz`), `contaminants.py`, `parameters.py`, `p1d.py`, `stats.py` (weighted quantiles, contours).
- `minimizer/` one best fit: `plotter.MinimizerPlotter(analysis, unblind=False)` (`from_results`, `star_simulations`, `best_fit_p1d`, `igm_histories`, `summary`, `plot_all`); `star.py` (`simulation_star_params`, `plot_star_simulations`; re-exports `contour_delta_chi2`, `ellipse_offsets` from `primitives.py` for lya_interface); `hull.py`.
- `fit/` quantities from a point or chain: `igm.py` (`igm_at_point`, `igm_histories_from_chain`, `igm_summary_table`), `illustrate.py` (contaminant residual scenarios).
- `chains/` `products.write_chain_products` (contours/summary next to a chain; called by `scripts/data/data_sampler.py` `chain_products`), `planck.py` (Planck/SPA chains from `data/planck_linP_chains`; see `chains/README.md`).
- `tables/` LaTeX tables (`igm.py`, `nuisance.py`, `variations.py`).
- Paper-level plotters: `variation_plotter.VariationPlotter`, `mock_recovery.MockRecoveryPlotter` (mock chains: contours minus truth, shifts in forecast sigma; registry in `scripts/validation/mock_recovery/`), `emulator_priors.EmulatorPriorPlotter`, `power_ratios.PowerRatioPlotter`, `cosmo_scaling.CosmoScalingPlotter`, `star_contours.StarContourPlotter`, `historical_linear_power.HistoricalLinearPowerPlotter`, `importance_sampling.py`, `forestflow_priors.py`.
- Shared helpers: `style.py` (`apply_house_style`, `styled`), `labels.parameter_label`, `io.py` (`save_figure`, `save_figure_data`, `zenodo_directory`), `primitives.py` (`plot_traces`, ellipses, contours), `literature.py` (DR1 reference values, `load_blinding_dr1`).

## Pitfalls
- Blinding: star values are blinded by default; `MinimizerPlotter(unblind=True)`, `PosteriorSamples.from_cup1d_folder(blinding=...)` and `--unblind` flags of `scripts/data/*.py` remove offsets. Never unblind by default in new code or figures.
- `blobs.npy` is dense `(step, walker, n_blob)` in `fitter.blob_names` order; older runs stored structured arrays: keep the `dtype.names` compatibility branches in `posterior/samples.py`.
- Chains are stored in unit-cube coordinates; convert with `Fitter` (`point_from_chain_row`, `get_all_params`) or `PosteriorSamples.from_cup1d_folder`, never by hand.
- `zenodo_directory()` defaults to `data/zenodo` (published arrays); set `CUP1D_ZENODO_DIR` to test figure notebooks without overwriting them.
- `p1d` diagnostics with several redshifts compute each z separately (per-z chi2 need not sum to the correlated total).
- lya_interface imports `style.styled`, `primitives.plot_traces`, `minimizer.star.contour_delta_chi2` / `ellipse_offsets`: keep these names and signatures.
