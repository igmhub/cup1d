"""T10: performance, grid convergence and matched-seed emcee for DR1+hires.

    JAX_ENABLE_X64=1 python t10_validation.py OUT.json [part ...]

Parts (default: all):
- ``performance``: setup, compilation, first and warmed evaluations of the
  NumPy likelihood and the JAX value, value+gradient, residual+Jacobian and
  batches (8, 64, 512; ``T10_BATCHES`` sets others), with peak RSS and, on GPU, peak device memory.
- ``convergence``: NumPy chi2 and covariance-whitened model shifts at the best
  fit and 4 posterior-scale points when the projection quadrature
  (``n_low``/``n_high`` doubled, ``k_perp_min`` 1e-5 and ``k_perp_max`` 200/Mpc), the
  emulator k grid (``n_k_emu`` doubled) or the fine k grid
  (``k_rebin_factor`` doubled) is refined. The baseline settings are not
  changed; these are separate analyses.
- ``emcee``: NumPy+emcee and JAX+emcee from the same walkers and seed
  (2 ndim + 2 walkers, 60 steps): the chains must coincide up to
  floating-point ties of the accept/reject decisions.
"""

import json
import os
import resource
import sys
import tempfile
import time

import numpy as np

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from cup1d import Analysis, Args  # noqa: E402

BASE = "configs/hires/hires_forestflow.yaml"
BEST = "scripts/validation/jax/results/t7_minimizer.json"


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def timed(f, *a, repeat=5):
    clock = time.perf_counter()
    jax.block_until_ready(f(*a))
    first = time.perf_counter() - clock
    clock = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(f(*a))
    return first, (time.perf_counter() - clock) / repeat


def best_fit():
    return np.asarray(json.load(open(BEST))["runs"]["ic/jax"]["cube"])


def performance():
    from cup1d.numerics.backend import get_backend
    from cup1d.numerics.likelihood import build_log_density, prepare_likelihood
    from cup1d.numerics.minimize import CompiledResiduals

    out = {"threads_cpu": len(os.sched_getaffinity(0)), "device": str(jax.devices()[0])}
    clock = time.perf_counter()
    analysis = Analysis(Args.from_yaml(BASE, verbose=False), out_folder=tempfile.mkdtemp(),
                        create_output=False)
    out["numpy_setup_seconds"] = time.perf_counter() - clock
    out["rss_after_numpy_setup_gb"] = rss_gb()
    fitter = analysis.fitter
    u = best_fit()
    first, warm = timed(lambda: fitter.log_prob(u), repeat=5)
    out["numpy_value"] = {"first": first, "warm": warm}
    rng = np.random.default_rng(1)
    for n in (8, 64):
        batch = np.clip(u + rng.normal(scale=0.01, size=(n, len(u))), 0, 1)
        clock = time.perf_counter()
        fitter.log_prob_and_blobs_batch(batch)
        out[f"numpy_batch_{n}_seconds"] = time.perf_counter() - clock

    clock = time.perf_counter()
    backend = get_backend("jax")
    prepared = prepare_likelihood(analysis.like, backend)
    evaluate, to_physical = build_log_density(prepared, backend)
    out["jax_prepare_seconds"] = time.perf_counter() - clock
    density = lambda c: evaluate(to_physical(c))["log_density"][0]
    value = jax.jit(density)
    value_grad = jax.jit(jax.value_and_grad(density))
    batch_f = jax.jit(lambda c: evaluate(to_physical(c))["legacy_log_posterior"])
    uj = jnp.asarray(u)
    for name, f in (("value", value), ("value_and_grad", value_grad)):
        first, warm = timed(f, uj, repeat=20)
        out[f"jax_{name}"] = {"compile_and_first": first, "warm": warm}
    compiled = CompiledResiduals(analysis.like)
    clock = time.perf_counter()
    compiled.jacobian(u)
    out["jax_residual_jacobian"] = {"compile_and_first": time.perf_counter() - clock}
    clock = time.perf_counter()
    for k in range(10):
        compiled.jacobian(u + 1e-6 * (k + 1))
    out["jax_residual_jacobian"]["warm"] = (time.perf_counter() - clock) / 10
    # T10_BATCHES="8 64 512 2048 8192" for GPUs (large batches are where they pay off)
    for n in [int(v) for v in os.environ.get("T10_BATCHES", "8 64 512").split()]:
        batch = jnp.asarray(np.clip(u + rng.normal(scale=0.01, size=(n, len(u))), 0, 1))
        first, warm = timed(batch_f, batch, repeat=3)
        out[f"jax_batch_{n}"] = {"compile_and_first": first, "warm": warm, "per_point": warm / n}
    out["rss_peak_gb"] = rss_gb()
    stats = jax.devices()[0].memory_stats() or {}
    if "peak_bytes_in_use" in stats:
        out["device_peak_gb"] = stats["peak_bytes_in_use"] / 1e9
    out["check_log_density_best_fit"] = {"jax": float(value(uj)), "numpy": float(fitter.log_prob(u))}
    return out


def convergence():
    u = best_fit()
    base = Analysis(Args.from_yaml(BASE, verbose=False), out_folder=tempfile.mkdtemp(),
                    create_output=False)
    rng = np.random.default_rng(5)
    cov = np.asarray(json.load(open(BEST))["gauss_newton_errors"]["jax_joint"]) ** 2
    points = {"best_fit": u}
    while len(points) < 5:
        p = np.clip(u + rng.normal(size=len(u)) * np.sqrt(cov), 0.001, 0.999)
        if np.isfinite(base.fitter.get_chi2(p)):
            points[f"posterior_{len(points)}"] = p
    whiten = np.linalg.cholesky(np.asarray(base.like.joint_icov_P1D_kms)).T

    def model_vector(analysis, cube):
        like = analysis.like
        values = analysis.fitter.parameters_from_sampling_point(cube)
        r = like.whitened_residuals(values, like.whitening_blocks())
        return None if r is None else np.asarray(r)

    reference = {name: (base.fitter.get_chi2(p), model_vector(base, p)) for name, p in points.items()}
    variants = {
        "quadrature_2x": {"projection": {"n_low": 64, "n_high": 64}},
        # k_perp_max is limited by the fiducial linear-power table of LaCE
        # (k <= 210/Mpc): 300/Mpc raises there
        "kperp_range_wide": {"projection": {"k_perp_min_iMpc": 1e-5, "k_perp_max_iMpc": 200.0}},
        "n_k_emu_2x": {"n_k_emu": 128},
        "k_rebin_factor_2x": {"k_rebin_factor": 64},
    }
    out = {"reference_chi2": {k: float(v[0]) for k, v in reference.items()}}
    for label, override in variants.items():
        clock = time.perf_counter()
        analysis = Analysis(Args.from_yaml(BASE, verbose=False, **override),
                            out_folder=tempfile.mkdtemp(), create_output=False)
        rows = {}
        for name, p in points.items():
            chi2 = analysis.fitter.get_chi2(p)
            r = model_vector(analysis, p)
            r0 = reference[name][1]
            rows[name] = {"chi2": float(chi2), "delta_chi2": float(chi2 - reference[name][0]),
                          "whitened_shift_norm": None if r is None or r0 is None
                          else float(np.linalg.norm(r - r0)),
                          "whitened_shift_max": None if r is None or r0 is None
                          else float(np.max(np.abs(r - r0)))}
        out[label] = {"override": override, "points": rows, "seconds": time.perf_counter() - clock}
        print(label, json.dumps(rows), flush=True)
    return out


def emcee_matched(n_steps=60):
    import emcee

    analysis = Analysis(Args.from_yaml(BASE, verbose=False, numerical_backend="jax"),
                        out_folder=tempfile.mkdtemp(), create_output=False)
    fitter = analysis.fitter
    u = best_fit()
    nwalkers = 2 * fitter.ndim + 2
    fitter.nwalkers = nwalkers
    cov = np.asarray(json.load(open(BEST))["gauss_newton_errors"]["jax_joint"]) ** 2
    fitter.mle_covariance_cube = np.diag(cov)
    fitter.rng = np.random.default_rng(11)
    p0 = fitter.get_initial_walkers(pini=u)
    out = {"nwalkers": nwalkers, "n_steps": n_steps}
    chains = {}
    for name, func in (("jax", fitter._jax_log_prob_and_blobs_batch),
                       ("numpy", fitter.log_prob_and_blobs)):
        vectorize = name == "jax"
        sampler = emcee.EnsembleSampler(nwalkers, fitter.ndim, func, vectorize=vectorize,
                                        blobs_dtype=float)
        sampler.random_state = np.random.RandomState(123).get_state()
        clock = time.perf_counter()
        sampler.run_mcmc(p0.copy(), n_steps, skip_initial_state_check=True)
        out[f"{name}_seconds"] = time.perf_counter() - clock
        out[f"{name}_acceptance"] = float(np.mean(sampler.acceptance_fraction))
        chains[name] = (sampler.get_chain(), sampler.get_log_prob(), sampler.get_blobs())
        print(name, out[f"{name}_seconds"], flush=True)
    (cj, lj, bj), (cn, ln, bn) = chains["jax"], chains["numpy"]
    same = np.all(cj == cn, axis=-1)
    out["identical_walker_steps_fraction"] = float(np.mean(same))
    first = np.argwhere(~same)
    out["first_divergence_step"] = None if len(first) == 0 else int(first[:, 0].min())
    ok = same & (ln > -1e99)
    out["max_abs_delta_log_posterior_identical_points"] = float(np.max(np.abs(lj[ok] - ln[ok])))
    out["max_abs_delta_blob_identical_points"] = float(np.nanmax(np.abs(bj[ok] - bn[ok])))
    out["mean_chi2_jax"] = float(np.mean(-2 * lj[lj > -1e99]))
    return out


def main(path, parts):
    results = json.load(open(path)) if os.path.exists(path) else {}
    for part in parts:
        print("===", part, flush=True)
        results[part] = {"performance": performance, "convergence": convergence,
                         "emcee": emcee_matched}[part]()
        json.dump(results, open(path, "w"), indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["performance", "convergence", "emcee"])
