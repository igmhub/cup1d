"""Where the time of one emcee step goes with the JAX batch posterior (run on the device to profile).

Every timing is repeated (``REPEATS``, at least 5) after one discarded call (JAX compiles a new
shape at its first call); the median is reported, with the 16-84% range.

1. The compiled batch posterior alone (device time, block_until_ready) and through the function
   emcee calls (``Fitter._jax_log_prob_batch``: log posterior only, host copy), for batches of
   1 to 4096 points in powers of two. emcee's ensemble moves update the walkers in two halves,
   so N walkers mean two calls of N/2 per step.
2. DE chains of ``steps`` steps (default 250) on the mpg_central posterior from its best fit,
   512, 1024 and 2048 walkers, no blobs, chain in memory (``BufferedHDFBackend``, as in
   production): every step timed, median time per step split into likelihood and the rest.

    python scripts/validation/jax/profile_gpu_step.py <minimizer_results.npy> <out.json> [steps] [h5 folder]
"""
import json
import os
import sys
import time

import emcee
import numpy as np

from cup1d.inference.analysis import Analysis
from cup1d.inference.emcee_backend import BufferedHDFBackend

REPEATS = 7
results, out_path = sys.argv[1], sys.argv[2]
steps = int(sys.argv[3]) if len(sys.argv) > 3 else 250
h5_folder = sys.argv[4] if len(sys.argv) > 4 else os.path.dirname(os.path.abspath(out_path))

analysis = Analysis.from_results(results)
fitter = analysis.fitter
if fitter.numerical_backend != "jax":
    fitter.set_numerical_backend("jax")
import jax
import jax.numpy as jnp

device = str(jax.devices()[0])
print(f"device {device}, {fitter.ndim} parameters, {REPEATS} repeats (first call discarded), median",
      flush=True)
compiled = fitter.compiled_residuals
rng = np.random.default_rng(1)
centre = np.asarray(fitter.mle_cube, dtype=float)


def points(n):
    """Points around the best fit (unit cube), as walkers near the typical set."""
    return np.clip(centre + 0.01 * rng.normal(size=(n, fitter.ndim)), 0.0, 1.0)


def summary(ms):
    ms = np.asarray(ms, dtype=float)
    return {"median_ms": float(np.median(ms)), "p16_ms": float(np.percentile(ms, 16)),
            "p84_ms": float(np.percentile(ms, 84)), "n": int(ms.size)}


def timed(function, repeats=REPEATS):
    function()  # discarded: compilation of this shape
    out = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        out.append(1e3 * (time.perf_counter() - start))
    return summary(out)


report = {"device": device, "ndim": fitter.ndim, "repeats": REPEATS, "batch": [], "chains": []}
for n in [2**i for i in range(13)]:
    x = points(n)
    xj = jnp.asarray(x)
    device_ms = timed(lambda: jax.block_until_ready(compiled.evaluate_batch(xj)))
    wrapper_ms = timed(lambda: fitter._jax_log_prob_batch(x))
    report["batch"].append({"points": n, "compiled": device_ms, "emcee_function": wrapper_ms})
    print(f"batch {n:5d}: compiled {device_ms['median_ms']:7.2f} ms "
          f"[{device_ms['p16_ms']:.2f}-{device_ms['p84_ms']:.2f}], emcee function "
          f"{wrapper_ms['median_ms']:7.2f} ms, {1e3 * device_ms['median_ms'] / n:8.1f} us/point", flush=True)

for nwalkers in (512, 1024, 2048):
    like_ms = []

    def log_func(values):
        start = time.perf_counter()
        out = fitter._jax_log_prob_batch(values)
        like_ms.append(1e3 * (time.perf_counter() - start))
        return out

    path = os.path.join(h5_folder, f"profile_{nwalkers}.h5")
    if os.path.exists(path):
        os.remove(path)  # this script's own scratch file from an earlier run
    backend = BufferedHDFBackend(path, flush_every=5000)
    backend.reset(nwalkers, fitter.ndim)
    sampler = emcee.EnsembleSampler(nwalkers, fitter.ndim, log_func, vectorize=True, backend=backend,
                                    moves=[(emcee.moves.DEMove(), 1.0)])
    state = sampler.run_mcmc(points(nwalkers), 5, progress=False)  # discarded: compiles N/2 and N
    like_ms.clear()
    step_ms, step_like = [], []
    clock = time.perf_counter()
    for _ in sampler.sample(state, iterations=steps, progress=False):
        now = time.perf_counter()
        step_ms.append(1e3 * (now - clock))
        step_like.append(sum(like_ms))
        like_ms.clear()
        clock = now
    flush_start = time.perf_counter()
    backend.flush()
    flush_ms = 1e3 * (time.perf_counter() - flush_start)
    acceptance = float(np.mean(sampler.acceptance_fraction))
    os.remove(path)
    step, like = summary(step_ms), summary(step_like)
    other = summary(np.asarray(step_ms) - np.asarray(step_like))
    row = {"walkers": nwalkers, "steps": steps, "step": step, "likelihood": like, "other": other,
           "flush_ms": flush_ms, "acceptance": acceptance}
    report["chains"].append(row)
    print(f"emcee {nwalkers} walkers: {step['median_ms']:.2f} ms/step "
          f"[{step['p16_ms']:.2f}-{step['p84_ms']:.2f}] = likelihood {like['median_ms']:.2f} "
          f"(2 calls of {nwalkers // 2}) + rest {other['median_ms']:.2f}; "
          f"{1e3 * step['median_ms'] / nwalkers:.1f} us per walker-step; flush of {steps} steps "
          f"{flush_ms:.0f} ms; acceptance {row['acceptance']:.2f}", flush=True)

with open(out_path, "w") as handle:
    json.dump(report, handle, indent=1)
print(f"wrote {out_path}", flush=True)
