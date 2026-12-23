"""Redo igm_histories and params_vs_star_* of the base3 forecast and mock chains (filtering-scale panel and
truths, 2026-12-21) without resampling. Usage: python replot_products.py <chain_1> [<chain_1> ...]"""
import sys

from cup1d.inference import Analysis
from cup1d.postprocessing.posterior.plotter import PosteriorPlotter

for folder in sys.argv[1:]:
    an = Analysis.from_results(f"{folder}/sampler_results.npy")
    plotter = PosteriorPlotter.from_analysis(an)
    plotter.igm_histories()
    plotter.parameters_vs_star()
    print("done", folder, flush=True)
