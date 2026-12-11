"""MPI only when the run has several MPI tasks.

Importing ``mpi4py.MPI`` initializes MPI. A single-process run (JAX on a GPU or
on one CPU process, a notebook, a plain ``python`` call) never communicates, and
starting MPI there only adds start-up time and failure modes (on GPU nodes, Cray
MPICH aborts at start-up when ``MPICH_GPU_SUPPORT_ENABLED`` is set and the GTL
library is not linked). :func:`get_comm` returns ``MPI.COMM_WORLD`` only when the
process was started as one of several MPI tasks, and otherwise a serial
communicator with the same methods (rank 0, size 1), without importing mpi4py.

``CUP1D_MPI=1`` forces MPI, ``CUP1D_MPI=0`` forbids it.
"""

import os
import socket

# task counts set by the launchers: Cray PMI (srun on Perlmutter), Slurm, PMI-2,
# MPICH Hydra and Open MPI
_TASK_COUNT_VARIABLES = (
    "PMI_SIZE",
    "SLURM_STEP_NUM_TASKS",
    "PMI_SIZE_",
    "MPI_LOCALNRANKS",
    "OMPI_COMM_WORLD_SIZE",
)

_COMM = None


def mpi_wanted():
    """Whether this process is one of several MPI tasks (or ``CUP1D_MPI`` says so)."""
    forced = os.environ.get("CUP1D_MPI", "").strip().lower()
    if forced in ("1", "true", "yes"):
        return True
    if forced in ("0", "false", "no"):
        return False
    for name in _TASK_COUNT_VARIABLES:
        value = os.environ.get(name, "")
        if value.isdigit() and int(value) > 1:
            return True
    return False


class SerialComm:
    """Stand-in for ``MPI.COMM_WORLD`` in a single process: rank 0 of 1."""

    def Get_rank(self):
        return 0

    def Get_size(self):
        return 1

    def bcast(self, obj, root=0):
        return obj

    def gather(self, obj, root=0):
        return [obj]

    def allgather(self, obj):
        return [obj]

    def scatter(self, objs, root=0):
        return objs[0]

    def barrier(self):
        return None

    Barrier = barrier

    def send(self, obj, dest, tag=0):
        raise RuntimeError("SerialComm.send: no other rank in a single-process run")

    def recv(self, source=0, tag=0):
        raise RuntimeError("SerialComm.recv: no other rank in a single-process run")


def get_comm():
    """``MPI.COMM_WORLD`` in a multi-task run, else a :class:`SerialComm` (cached)."""
    global _COMM
    if _COMM is None:
        if mpi_wanted():
            from mpi4py import MPI

            _COMM = MPI.COMM_WORLD
        else:
            _COMM = SerialComm()
    return _COMM


def using_mpi():
    """Whether :func:`get_comm` returns a real MPI communicator."""
    return not isinstance(get_comm(), SerialComm)


def processor_name():
    """``MPI.Get_processor_name()`` with MPI, the host name without."""
    if using_mpi():
        from mpi4py import MPI

        return MPI.Get_processor_name()
    return socket.gethostname()
