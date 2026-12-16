"""emcee HDF5 backend that keeps the whole chain in memory and writes it in blocks.

emcee's ``HDFBackend.save_step`` opens the file and writes one row of the
chain, log posterior and blobs at every step, into small HDF5 chunks: with 1024
walkers and 53 parameters that costs ~55 ms per step on $SCRATCH (~30 ms with
512), several times the GPU evaluation of the step. Its ``iteration``
property and every read (``get_chain``, ``get_autocorr_time``, ...) also go to
the file, so the convergence checks and the end of a run read GBs again.

:class:`BufferedHDFBackend` keeps the whole chain (coordinates, log posterior,
blobs if any) in memory, preallocated when emcee grows the backend before
sampling, and writes the new steps to the file every ``flush_every`` steps, in
one open. Reads are answered from memory; a chain that continues (or a stopped
chain read again) is loaded from the file once. Memory: steps x walkers x
(ndim + 1) x 8 bytes, e.g. 15 GB for 70k steps x 512 walkers x 53 parameters.
The file layout is emcee's own: an existing ``emcee_chain.h5`` continues, and
the result reads with the plain ``HDFBackend``. Steps not yet written when the
process dies are lost (at most ``flush_every``); :meth:`flush` is called at the
end of the sampling and when the job receives SIGTERM (Slurm time limit).
"""

import numpy as np
from emcee.backends import HDFBackend


class BufferedHDFBackend(HDFBackend):
    """``HDFBackend`` with the chain in memory, written every ``flush_every`` steps."""

    def __init__(self, filename, flush_every=5000, **kwargs):
        super().__init__(filename, **kwargs)
        self.flush_every = max(int(flush_every), 1)
        self._mem = None  # {"chain", "log_prob", "blobs"} arrays with room for the run
        self._n = 0  # steps in memory
        self._file_iteration = 0  # steps in the file
        self._pending_accepted = None
        self._accepted_file = None  # accepted counts in the file (memory copy)
        self._random_state = None
        self._flushing = False

    # --------------------------------------------------------------- memory

    def _load(self):
        """The stored chain into memory (once)."""
        if self._mem is not None:
            return
        if not self.initialized:
            raise AttributeError("the backend is not initialized (reset it first)")
        with super().open() as f:
            g = f[self.name]
            n = int(g.attrs["iteration"])
            self._mem = {"chain": g["chain"][:n], "log_prob": g["log_prob"][:n],
                         "blobs": g["blobs"][:n] if g.attrs["has_blobs"] else None}
            self._accepted_file = np.asarray(g["accepted"][:])
            nwalkers = int(g.attrs["nwalkers"])
        self._n = self._file_iteration = n
        self._pending_accepted = np.zeros(nwalkers, dtype=int)

    def _reserve(self, steps, blobs=None):
        """Room for ``steps`` steps in memory (keeps what is there)."""
        self._load()
        have = self._mem["chain"].shape[0]
        if have >= steps:
            return
        for name in ("chain", "log_prob", "blobs"):
            old = self._mem[name]
            if old is None:
                if name == "blobs" and blobs is not None:
                    old = np.empty((0,) + np.shape(blobs), dtype=np.asarray(blobs).dtype)
                else:
                    continue
            new = np.empty((steps,) + old.shape[1:], dtype=old.dtype)
            new[: self._n] = old[: self._n]
            self._mem[name] = new

    # ---------------------------------------------------------- emcee hooks

    def open(self, mode="r"):
        """Write the steps not yet in the file before any other access to it."""
        if self._mem is not None and self._n > self._file_iteration and not self._flushing \
                and not self.read_only:
            self.flush()
        return super().open(mode)

    def reset(self, nwalkers, ndim):
        super().reset(nwalkers, ndim)
        self._mem = {"chain": np.empty((0, nwalkers, ndim)), "log_prob": np.empty((0, nwalkers)),
                     "blobs": None}
        self._n = self._file_iteration = 0
        self._pending_accepted = np.zeros(nwalkers, dtype=int)
        self._accepted_file = np.zeros(nwalkers, dtype=int)
        self._random_state = None

    def grow(self, ngrow, blobs):
        """emcee's growth of the file before sampling, and the same room in memory."""
        self._load()
        if self._n > self._file_iteration:
            self.flush()
        super().grow(ngrow, blobs)
        self._reserve(self._n + ngrow, blobs=blobs)

    @property
    def iteration(self):
        if self._mem is None:
            return int(super().iteration)
        return self._n

    @property
    def accepted(self):
        if self._accepted_file is None:
            return super().accepted
        return self._accepted_file + self._pending_accepted

    @property
    def random_state(self):
        return self._random_state if self._random_state is not None else super().random_state

    def save_step(self, state, accepted):
        """Keep the step in memory; write the new steps once ``flush_every`` are held."""
        self._load()
        if self._n >= self._mem["chain"].shape[0]:
            self._reserve(self._n + self.flush_every,
                          blobs=state.blobs)
        self._mem["chain"][self._n] = state.coords
        self._mem["log_prob"][self._n] = state.log_prob
        if state.blobs is not None:
            self._mem["blobs"][self._n] = state.blobs
        self._pending_accepted += np.asarray(accepted, dtype=int)
        self._random_state = state.random_state
        self._n += 1
        if self._n - self._file_iteration >= self.flush_every:
            self.flush()

    def get_value(self, name, flat=False, thin=1, discard=0):
        """Chain values from memory (emcee's ``get_chain``, ``get_log_prob``, ``get_blobs``)."""
        if name not in ("chain", "log_prob", "blobs"):
            return super().get_value(name, flat=flat, thin=thin, discard=discard)
        self._load()
        if self._n <= 0:
            raise AttributeError("you must run the sampler with 'store == True' before accessing the results")
        values = self._mem[name]
        if values is None:
            return None
        values = values[discard + thin - 1: self._n: thin]
        if flat:
            values = values.reshape((-1,) + values.shape[2:])
        return values

    def flush(self):
        """Write the steps not yet in the file (one open, contiguous slices)."""
        if self._mem is None or self._n <= self._file_iteration or self.read_only:
            return
        self._flushing = True
        try:
            start, end = self._file_iteration, self._n
            with super().open("a") as f:
                g = f[self.name]
                if int(g.attrs["iteration"]) != start:
                    raise RuntimeError(f"{self.filename}: file has {g.attrs['iteration']} steps, "
                                       f"memory expects {start}")
                if g["chain"].shape[0] < end:  # emcee grows the datasets before sampling
                    raise RuntimeError(f"{self.filename}: room for {g['chain'].shape[0]} steps, "
                                       f"{end} needed")
                g["chain"][start:end] = self._mem["chain"][start:end]
                g["log_prob"][start:end] = self._mem["log_prob"][start:end]
                if self._mem["blobs"] is not None:
                    g["blobs"][start:end] = self._mem["blobs"][start:end]
                g["accepted"][:] += self._pending_accepted
                self._accepted_file = np.asarray(g["accepted"][:])
                for i, value in enumerate(self._random_state):
                    g.attrs[f"random_state_{i}"] = value
                g.attrs["iteration"] = end
            self._pending_accepted[:] = 0
            self._file_iteration = end
        finally:
            self._flushing = False
