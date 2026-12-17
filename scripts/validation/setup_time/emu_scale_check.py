"""Which P1D scales the emulator covariance of synthetic data (emu_cov_p1d), and its effect on chi2.

    python scripts/validation/setup_time/emu_scale_check.py config.yaml [mode] [add_noise]
"""
import sys

import numpy as np

from cup1d import Analysis, Args

config = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "lya"
noise = len(sys.argv) > 3 and sys.argv[3] == "noise"
args = Args.from_yaml(config, verbose=False)
args.emu_cov_p1d, args.add_noise, args.numerical_backend = mode, noise, "numpy"
analysis = Analysis(args, out_folder="/pscratch/sd/j/jjchaves/setup_profile/emu_scale", create_output=False)
fitter = analysis.fitter
for key, data in fitter.like.data.items():
    ratio = np.concatenate(data.P1Dsmooth_kms) / np.concatenate(data.P1D_kms)
    print(f"{key}: scale P1D / data P1D: min {ratio.min():.3f} median {np.median(ratio):.3f} max {ratio.max():.3f}")
cube = fitter.sampling_point_from_parameters()
print(f"mode={mode} noise={noise}: chi2 at the truth/initial point {fitter.get_chi2(cube):.3f}", flush=True)
