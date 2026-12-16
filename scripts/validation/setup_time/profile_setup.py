"""Time the setup of a cup1d run before the minimizer/sampler starts (login-node CPU).

Stages: imports, Args from the YAML, Analysis (data, emulator, theory, likelihood), JAX compile of
the batch posterior and of the residual Jacobian. A cProfile of the whole is written next to the
output for the slowest functions.

    JAX_PLATFORMS=cpu python scripts/validation/setup_time/profile_setup.py [config.yaml] [--out DIR]
"""
import argparse
import cProfile
import os
import pstats
import sys
import time

T0 = time.time()
STAMPS = []


def stamp(label):
    STAMPS.append((label, time.time()))
    previous = STAMPS[-2][1] if len(STAMPS) > 1 else T0
    print(f"[setup] {label:40s} {STAMPS[-1][1] - previous:7.1f} s  (total {STAMPS[-1][1] - T0:6.1f} s)", flush=True)


def run(config, out):
    import numpy as np

    from cup1d.inference.analysis import Analysis
    from cup1d.configuration.args import Args
    stamp("imports (cup1d, numpy, jax via cup1d)")

    args = Args.from_yaml(config, verbose=False, path_out=out, out_folder=None)
    stamp("Args.from_yaml")

    analysis = Analysis(args, out_folder=args.out_folder)
    stamp("Analysis(args)")

    fitter = analysis.fitter
    cube = np.full(fitter.ndim, 0.5)
    fitter.log_prob(cube)
    stamp("first log-posterior (compile)")
    batch = np.clip(0.5 + 0.01 * np.random.default_rng(0).standard_normal((128, fitter.ndim)), 0, 1)
    print(f"[setup] numerical backend: {fitter.numerical_backend}", flush=True)
    if getattr(fitter, "compiled_residuals", None) is not None:
        fitter._jax_log_prob_batch(batch)
        stamp("first batch of 128 (compile)")
        try:
            fitter.compiled_residuals.jacobian(cube)
        except Exception as error:
            print(f"[setup] jacobian call failed: {error!r}", flush=True)
        stamp("first residual Jacobian (compile)")
    return analysis


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", default="configs/forecasts/DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_dr1cont.yaml")
    parser.add_argument("--out", default=os.path.expandvars("$SCRATCH/setup_profile"))
    a = parser.parse_args()
    os.makedirs(a.out, exist_ok=True)
    profile = cProfile.Profile()
    profile.enable()
    try:
        run(a.config, a.out)
    finally:
        profile.disable()
    path = os.path.join(a.out, "setup.prof")
    profile.dump_stats(path)
    stats = pstats.Stats(path)
    stats.sort_stats("cumulative").print_stats(80)


if __name__ == "__main__":
    main()
