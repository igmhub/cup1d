import numpy as np

from lace.configuration import get_path_repo  # noqa: F401  (re-exported)
from lace.utils.chains import purge_chains as _lace_purge_chains
from lace.utils.misc import split_string  # noqa: F401  (re-exported)


def purge_chains(ln_prop_chains, nsplit=4, abs_diff=15):
    """Select walkers with stable, sufficiently high log-probability histories.

    Thin wrapper around :func:`lace.utils.chains.purge_chains` that keeps the
    cup1d defaults (threshold relative to the global median) and return format.

    Parameters
    ----------
    ln_prop_chains : ndarray
        Chain log-probabilities with sampling steps on axis zero.
    nsplit : int, default: 4
        Number of temporal chunks used for stability checks.
    abs_diff : float, default: 15
        Allowed chunk variation and distance below the global median.

    Returns
    -------
    keep, keep_not : ndarray
        Walker indices satisfying or failing both convergence heuristics.
    """
    minval = np.median(ln_prop_chains) - abs_diff
    both = _lace_purge_chains(
        ln_prop_chains, nsplit=nsplit, abs_diff=abs_diff, minval=minval
    )
    keep = np.argwhere(both)[:, 0]
    keep_not = np.argwhere(~both)[:, 0]

    return keep, keep_not


def is_number_string(value):
    """Return whether a value can be converted to a floating-point number.

    Parameters
    ----------
    value : object
        Candidate numeric representation.

    Returns
    -------
    bool
        Whether ``float(value)`` succeeds.
    """
    try:
        float(value)  # Try to convert to a float
        return True
    except ValueError:
        return False


# Function to generate n discrete colors from any continuous colormap
def get_discrete_cmap(n, base_cmap="jet"):
    """Construct a discrete Matplotlib colormap through the style helper.

    Parameters
    ----------
    n : int
        Number of colors.
    base_cmap : str, default: "jet"
        Matplotlib colormap name.

    Returns
    -------
    matplotlib.colors.ListedColormap
        Discrete sampled colormap.
    """
    from cup1d.postprocessing.style import get_discrete_cmap as _plot

    return _plot(n, base_cmap)


def create_print_function(verbose=True):
    """Create a rank-zero MPI-aware print function.

    Parameters
    ----------
    verbose : bool, default: True
        Default verbosity; a call can override it with its own ``verbose``.

    Returns
    -------
    callable
        Function accepting ``*args`` and a ``verbose`` keyword. It prints only
        from rank zero.
    """

    from cup1d.utils.mpi import get_comm

    mpi_rank = get_comm().Get_rank()

    default = verbose

    def print_new(*args, verbose=None):
        """Print from rank zero if verbose (per call, else the default)."""
        if (default if verbose is None else verbose) and mpi_rank == 0:
            print(*args, flush=True)

    return print_new


def get_output_root():
    """Root against which a relative ``out_folder`` (and the default chain folder) resolve.

    ``$CUP1D_OUTPUT_ROOT`` if set, else ``$SCRATCH/out_DESI_DR1`` (NERSC), else the
    current directory. A relative ``out_folder`` such as ``./mock_mpg_central/...``
    therefore never lands inside the repository a script happens to run from.
    """
    import os
    from pathlib import Path

    root = os.environ.get("CUP1D_OUTPUT_ROOT")
    if root:
        return Path(root).expanduser()
    scratch = os.environ.get("SCRATCH")
    if scratch:
        return Path(scratch) / "out_DESI_DR1"
    return Path.cwd()

