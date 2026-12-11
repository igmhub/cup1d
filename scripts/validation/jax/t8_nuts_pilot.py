"""T8: NUTS pilot on the DR1+hires baseline (forest_mpg_gp), JAX backend.

Starts 4 chains at dispersed admissible points around a best fit (Gaussian
with the inverse joint Gauss-Newton curvature plus the flat-prior term, as
the emcee walkers), uses that covariance as initial mass matrix, and reports
the plan's gates (rank R-hat, bulk/tail ESS, divergences, tree depth,
E-BFMI), timings and posterior summaries. Star parameters stay blinded:
only their offsets from the chain mean are reported.

    JAX_ENABLE_X64=1 python t8_nuts_pilot.py BEST_FIT.json OUT.npz [warmup draws]
"""

import json
import os
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
# one host device per chain (chain_method="parallel")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from cup1d import Analysis, Args  # noqa: E402
from cup1d.inference.numpyro_sampler import LikelihoodNuts, NutsSettings, gates, summarize  # noqa: E402
from cup1d.numerics.minimize import CompiledResiduals, gauss_newton_hessian  # noqa: E402


def main(best_path, out_path, warmup=500, draws=500):
    clock = time.perf_counter()
    args = Args.from_yaml("configs/hires/hires_forestflow.yaml", verbose=False)
    analysis = Analysis(args, out_folder=tempfile.mkdtemp(), create_output=False)
    fitter = analysis.fitter
    best = np.asarray(json.load(open(best_path))["runs"]["ic/jax"]["cube"])
    timing = {"analysis_setup": time.perf_counter() - clock}

    clock = time.perf_counter()
    nuts = LikelihoodNuts(analysis.like)
    timing["prepare"] = time.perf_counter() - clock
    density = jax.jit(nuts.log_density_cube)
    value_grad = jax.jit(jax.value_and_grad(nuts.log_density_cube))
    forward_grad = jax.jit(lambda u: (nuts.log_density_cube(u), jax.jacfwd(nuts.log_density_cube)(u)))
    u0 = jnp.asarray(best)
    for name, f in (("value", density), ("value_and_grad_reverse", value_grad), ("value_and_grad_forward", forward_grad)):
        clock = time.perf_counter()
        jax.block_until_ready(f(u0))
        timing[f"compile_{name}"] = time.perf_counter() - clock
        clock = time.perf_counter()
        for _ in range(5):
            jax.block_until_ready(f(u0))
        timing[f"warm_{name}"] = (time.perf_counter() - clock) / 5
    print(timing, flush=True)
    lp_best = float(density(u0))
    print("log density at best fit", lp_best, "numpy log_prob", fitter.log_prob(best), flush=True)

    compiled = CompiledResiduals(analysis.like)
    fitter.mle_cube = best
    curvature = gauss_newton_hessian(fitter, compiled, cube=best, joint=True)
    cov = np.linalg.inv(curvature + 12.0 * np.eye(len(best)))
    rng = np.random.default_rng(20261211)
    starts = []
    while len(starts) < 4:
        u = rng.multivariate_normal(best, cov)
        if np.all((u > 0.001) & (u < 0.999)) and np.isfinite(float(density(jnp.asarray(u)))):
            starts.append(u)
    starts = np.array(starts)
    print("start log densities", [float(density(jnp.asarray(u))) for u in starts], flush=True)

    settings = NutsSettings(num_warmup=warmup, num_samples=draws, num_chains=4, seed=20261211,
                            dense_mass=True, chain_method="parallel", progress_bar=False)

    raw = nuts.run(starts, settings, log=print, cube_covariance=cov)
    names = nuts.names
    summary = summarize(raw["cube"], names, raw)
    checks = gates(summary)
    blob_names = list(raw["blobs"])
    blob_draws = np.stack([raw["blobs"][n] for n in blob_names], -1)
    blob_summary = summarize(blob_draws, blob_names)
    for v in blob_summary["per_parameter"].values():  # blinded: no absolute star values
        for key in ("mean", "q05", "q50", "q95"):
            v.pop(key, None)
    report = {
        "timing": timing, "settings": {k: v for k, v in vars(settings).items()},
        "log_density_best_fit": lp_best, "gates": {k: bool(v) for k, v in checks.items()},
        "summary": {k: v for k, v in summary.items()}, "blob_summary": blob_summary,
        "support_fraction": float(np.mean(raw["support"])),
        "chi2_min": float(np.min(raw["chi2"])), "chi2_mean": float(np.mean(raw["chi2"])),
    }
    json.dump(report, open(out_path.replace(".npz", ".json"), "w"), indent=1, default=float)
    np.savez(out_path, cube=raw["cube"], log_posterior=raw["log_posterior"], chi2=raw["chi2"],
             potential_energy=raw["potential_energy"], diverging=raw["diverging"],
             num_steps=raw["num_steps"], accept_prob=raw["accept_prob"], energy=raw["energy"],
             starts=starts, names=np.array(names))
    print(json.dumps(report["gates"], indent=1))
    print("max R-hat", summary["max_rhat"], "min bulk ESS", summary["min_ess_bulk"],
          "min tail ESS", summary["min_ess_tail"], "seconds", summary["seconds"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5]))
