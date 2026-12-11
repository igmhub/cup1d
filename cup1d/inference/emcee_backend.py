"""emcee HDF5 backend that writes the chain in blocks instead of every step.

emcee's ``HDFBackend.save_step`` opens the file and writes one row of the
chain, log posterior and blobs at every step, into small HDF5 chunks: with 1024
walkers and 53 parameters that costs ~55 ms per step on $SCRATCH (~30 ms with
512), several times the GPU evaluation of the step (~12 ms). Its ``iteration``
property also opens the file, and cup1d reads it every step.

:class:`BufferedHDFBackend` keeps the steps in memory and writes them every
``flush_every`` steps, in one open of the file. Any read (``get_chain``,
``get_autocorr_time``, ``get_last_sample``, ...) first writes what is buffered,
so readers always see every step; ``iteration`` is answered from memory. The
file layout is emcee's own: an existing ``emcee_chain.h5`` continues, and the
result reads with the plain ``HDFBackend``. Steps still in memory when the
process dies are lost (at most ``flush_every``); :meth:`flush` is called at the
end of the sampling and when the job receives SIGTERM (Slurm time limit).
"""

import numpy as np
from emcee.backends import HDFBackend


class BufferedHDFBackend(HDFBackend):
    """``HDFBackend`` writing every ``flush_every`` steps (see module docstring)."""

    def __init__(self, filename, flush_every=5000, **kwargs):
        super().__init__(filename, **kwargs)
        self.flush_every = max(int(flush_every), 1)
        self._buffer = []
        self._file_iteration = None
        self._flushing = False

    def open(self, mode="r"):
        """Write the buffered steps before any access to the file."""
        if self._buffer and not self._flushing:
            self.flush()
        return super().open(mode)

    def reset(self, nwalkers, ndim):
        self._buffer = []
        super().reset(nwalkers, ndim)
        self._file_iteration = 0

    @property
    def iteration(self):
        if self._file_iteration is None:
            self._file_iteration = int(super().iteration)
        return self._file_iteration + len(self._buffer)

    def save_step(self, state, accepted):
        """Keep the step in memory; write the block once ``flush_every`` are held."""
        blobs = None if state.blobs is None else np.array(state.blobs, copy=True)
        self._buffer.append((np.array(state.coords, copy=True), np.array(state.log_prob, copy=True),
                             blobs, np.asarray(accepted, dtype=int).copy(), state.random_state))
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self):
        """Write the buffered steps to the file (one open, contiguous slices)."""
        if not self._buffer:
            return
        steps, self._flushing = self._buffer, True
        try:
            with super().open("a") as f:
                g = f[self.name]
                start = int(g.attrs["iteration"])
                end = start + len(steps)
                if g["chain"].shape[0] < end:  # emcee grows the datasets before sampling
                    raise RuntimeError(f"{self.filename}: room for {g['chain'].shape[0]} steps, "
                                       f"{end} needed")
                g["chain"][start:end] = np.stack([s[0] for s in steps])
                g["log_prob"][start:end] = np.stack([s[1] for s in steps])
                if steps[0][2] is not None:
                    g["blobs"][start:end] = np.stack([s[2] for s in steps])
                g["accepted"][:] += np.sum([s[3] for s in steps], axis=0)
                for i, value in enumerate(steps[-1][4]):
                    g.attrs[f"random_state_{i}"] = value
                g.attrs["iteration"] = end
            self._buffer = []
            self._file_iteration = end
        finally:
            self._flushing = False
