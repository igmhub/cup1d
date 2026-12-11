"""emcee's own cost per step (no likelihood): in memory, emcee's HDF5 backend (one write per step) and cup1d's
BufferedHDFBackend (one write every 5000 steps, flush included), by walker count.

The log posterior is a free function returning the same structure as Fitter._jax_log_prob_and_blobs_batch
(a list of (ln P, blob, blob) tuples), so the time measured is emcee + blob handling + storage only.
Usage: python profile_emcee_overhead.py <scratch folder> [steps]
"""
import sys, time
from pathlib import Path
import numpy as np
import emcee
from cup1d.inference.emcee_backend import BufferedHDFBackend

out = Path(sys.argv[1]); steps = int(sys.argv[2]) if len(sys.argv) > 2 else 300
ndim, nblob = 53, 2


def as_tuples(x):  # what the fitter returns today
    lp = -0.5 * np.sum(x**2, axis=1); b = np.stack([lp, lp], axis=1)
    return [(lp[i], *b[i]) for i in range(len(x))]


def run(nwalkers, backend_kind, fn):
    rng = np.random.default_rng(0)
    p0 = rng.normal(size=(nwalkers, ndim)) * 0.1
    backend = None
    if backend_kind in ("h5", "buffered"):
        f = out / f"{backend_kind}_{nwalkers}.h5"; f.unlink(missing_ok=True)
        backend = (emcee.backends.HDFBackend(str(f)) if backend_kind == "h5"
                   else BufferedHDFBackend(str(f), flush_every=5000))
        backend.reset(nwalkers, ndim)
    s = emcee.EnsembleSampler(nwalkers, ndim, fn, vectorize=True, blobs_dtype=float, backend=backend)
    t = time.perf_counter(); s.run_mcmc(p0, steps, progress=False)
    if backend_kind == "buffered":
        backend.flush()
    return 1e3 * (time.perf_counter() - t) / steps


for nw in (512, 530, 1024):
    row = {k: run(nw, b, fn) for k, b, fn in (("memory/tuples", "memory", as_tuples),
                                                ("h5/tuples", "h5", as_tuples),
                                                ("buffered/tuples", "buffered", as_tuples))}
    print(nw, " ".join(f"{k} {v:.1f} ms" for k, v in row.items()), flush=True)
