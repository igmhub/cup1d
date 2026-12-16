"""Dump the covariances and chi2 of a configuration (to compare code versions bit for bit).

    python scripts/validation/setup_time/dump_covariances.py config.yaml out.npz
"""
import sys

import numpy as np

from cup1d.configuration.args import Args
from cup1d.inference.analysis import Analysis

config, out = sys.argv[1:3]
args = Args.from_yaml(config, verbose=False, path_out="/pscratch/sd/j/jjchaves/setup_profile/dump", out_folder=None)
analysis = Analysis(args, out_folder=args.out_folder)
like = analysis.fitter.like
arrays = {}
for key, data in like.data.items():
    arrays[f"{key}/data_full_cov"] = np.asarray(data.full_cov_P1D_kms)
    arrays[f"{key}/data_full_cov_stat"] = np.asarray(data.full_cov_stat_P1D_kms)
    arrays[f"{key}/full_cov"] = np.asarray(like.full_cov_P1D_kms[key])
    for i, c in enumerate(like.cov_P1D_kms[key]):
        arrays[f"{key}/cov_{i}"] = np.asarray(c)
cube = np.full(analysis.fitter.ndim, 0.5)
arrays["chi2"] = np.array(analysis.fitter.get_chi2(cube))
np.savez(out, **arrays)
print("chi2", arrays["chi2"])
