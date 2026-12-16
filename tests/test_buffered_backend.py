"""BufferedHDFBackend writes the same file as emcee's HDFBackend (values, RNG state, resume)."""
import numpy as np
import emcee
import h5py

from cup1d.inference.emcee_backend import BufferedHDFBackend


def _log_prob(x):
    lp = -0.5 * np.sum(x**2, axis=1)
    return [(lp[i], lp[i], 2 * lp[i]) for i in range(len(x))]


def _run(backend, steps, p0=None, check_every=None):
    np.random.seed(1)  # emcee draws its RandomState from the global one at construction
    if p0 is None:
        backend.reset(12, 5)
    sampler = emcee.EnsembleSampler(12, 5, _log_prob, vectorize=True, blobs_dtype=float, backend=backend)
    # a fresh chain starts from fixed points; a resumed one from the stored state (with its RNG)
    p0 = np.random.default_rng(0).normal(size=(12, 5)) if p0 is None else backend.get_last_sample()
    for _ in sampler.sample(p0, iterations=steps):
        if check_every and sampler.iteration % check_every == 0:
            # a read in the middle sees every step so far
            assert backend.get_chain().shape[0] == sampler.iteration
    if hasattr(backend, "flush"):
        backend.flush()
    return sampler


def _read(path):
    with h5py.File(path, "r") as f:
        g = f["mcmc"]
        return ({k: g[k][...] for k in ("chain", "log_prob", "blobs", "accepted")},
                {k: v for k, v in g.attrs.items() if k.startswith("random_state") or k == "iteration"})


def test_buffered_backend_matches_emcee(tmp_path):
    plain, buffered = tmp_path / "plain.h5", tmp_path / "buffered.h5"
    _run(emcee.backends.HDFBackend(str(plain)), 150)
    backend = BufferedHDFBackend(str(buffered), flush_every=64)
    _run(backend, 150, check_every=50)
    assert backend.iteration == 150
    # resume both for 70 more steps (the stored RNG state and last sample are used)
    _run(emcee.backends.HDFBackend(str(plain)), 70, p0="resume")
    _run(BufferedHDFBackend(str(buffered), flush_every=64), 70, p0="resume")
    (a, attrs_a), (b, attrs_b) = _read(plain), _read(buffered)
    for key in a:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    assert attrs_a.keys() == attrs_b.keys()
    for key in attrs_a:
        np.testing.assert_array_equal(attrs_a[key], attrs_b[key], err_msg=key)
    assert attrs_b["iteration"] == 220


def _log_prob_only(x):
    return -0.5 * np.sum(x**2, axis=1)


def test_buffered_backend_memory_without_blobs(tmp_path):
    """No blobs: reads come from memory and equal the file; a read-only reload sees the same chain."""
    path = tmp_path / "chain.h5"
    backend = BufferedHDFBackend(str(path), flush_every=40)
    backend.reset(10, 4)
    np.random.seed(2)
    sampler = emcee.EnsembleSampler(10, 4, _log_prob_only, vectorize=True, backend=backend,
                                    moves=[(emcee.moves.DEMove(), 1.0)])
    sampler.run_mcmc(np.random.default_rng(3).normal(size=(10, 4)), 130, progress=False)
    in_memory = sampler.get_chain(discard=10, thin=3)
    assert sampler.get_blobs() is None
    backend.flush()
    plain = emcee.backends.HDFBackend(str(path), read_only=True)
    np.testing.assert_array_equal(plain.get_chain(discard=10, thin=3), in_memory)
    np.testing.assert_array_equal(plain.get_log_prob(), sampler.get_log_prob())
    np.testing.assert_array_equal(plain.accepted, backend.accepted)
    reloaded = BufferedHDFBackend(str(path), read_only=True)
    assert reloaded.iteration == 130
    np.testing.assert_array_equal(reloaded.get_chain(flat=True), sampler.get_chain(flat=True))
