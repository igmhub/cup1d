import copy
from functools import wraps
from collections.abc import Mapping
import os
from pathlib import Path
import time
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
import numpy as np

from cup1d.utils.provenance import code_versions
from cup1d.utils.warn_once import warn_once
from cup1d.inference.minimize import (inference_setting, lbfgsb_minimize, least_squares_minimize,
                                      nelder_mead_restarts)
from lace.cosmo.parameters import COSMOLOGY_PARAMETERS
from cup1d.utils.mpi import get_comm, processor_name

from cup1d.utils import blinding
from cup1d.inference.compute_hessian import get_hessian, get_hessian_rows
from cup1d.likelihood import parameter as parameter_space

# our own modules
from cup1d.utils.utils import create_print_function, get_output_root, purge_chains, split_string
from cup1d.utils.otypes import convert_otype, legacy_otype, parameter_otypes
from cup1d.utils.utils import get_path_repo
from cup1d.utils.various_dicts import (
    param_dict,
    param_dict_rev,
    blob_strings,
    blob_strings_orig,
)


def default_n_threads(n_free=2):
    """Return the number of numerical threads that leaves cores free.

    Parameters
    ----------
    n_free : int, default: 2
        Cores kept free for other tasks.

    Returns
    -------
    int
        ``max(1, n_available - n_free)``, where ``n_available`` counts the
        cores this process may run on.
    """
    try:
        n_available = len(os.sched_getaffinity(0))
    except AttributeError:  # not available on macOS
        n_available = os.cpu_count() or 1
    return max(1, n_available - n_free)


def _limited_threads(function=None, default=None):
    """Decorate a numerical method to cap BLAS/OpenMP and torch threads.

    The wrapped callable accepts an extra keyword ``n_threads`` (default
    ``default``, or :func:`default_n_threads`, i.e. all available cores but
    two). Both the threadpoolctl-managed backends and, when already imported,
    torch's intra-op pool are capped; previous settings are restored on exit.

    Parameters
    ----------
    function : callable, optional
        Callable evaluated within the temporary thread limit. Omitted when the
        decorator is called with options, ``@_limited_threads(default=1)``.
    default : int, optional
        Default ``n_threads`` of the wrapped callable.

    Returns
    -------
    callable
        Wrapped callable with the same metadata as ``function``.

    Notes
    -----
    The limit applies to every thread pool (two OpenBLAS and two OpenMP
    runtimes are loaded with LaCE), so their threads can add up. Single-point
    likelihood evaluations involve small matrices, for which BLAS threads only
    add overhead: with the CM2026 likelihood one evaluation takes ~14 ms on one
    thread and ~44 ms on 14, so single-point minimizers default to one thread.
    """
    if function is None:
        return lambda f: _limited_threads(f, default)

    @wraps(function)
    def wrapped(*args, n_threads=None, **kwargs):
        """Call ``function`` with at most ``n_threads`` numerical threads."""
        import sys

        if n_threads is None:
            n_threads = default_n_threads() if default is None else int(default)
        n_threads = int(n_threads)
        torch = sys.modules.get("torch")
        torch_threads = torch.get_num_threads() if torch is not None else None
        try:
            if torch is not None:
                torch.set_num_threads(n_threads)
            with threadpool_limits(limits=n_threads):
                return function(*args, **kwargs)
        finally:
            if torch is not None:
                torch.set_num_threads(torch_threads)

    return wrapped


def sampler_diagnostics(chain, acceptance, ensembles=1, names=None, thin=1, burn_in=None):
    """Convergence diagnostics of an emcee chain.

    Parameters
    ----------
    chain : ndarray, shape (n_steps, n_walkers, n_dim)
        Post-burn-in chain.
    acceptance : ndarray, shape (n_walkers,)
        Acceptance fraction of every walker.
    ensembles : int, default=1
        Number of independent ensembles, in consecutive blocks of walkers;
        with more than one, the Gelman--Rubin R of every parameter between
        ensembles.
    names : sequence of str, optional
        Parameter names.
    thin : int, default=1
        Thinning of ``chain``: ``n_steps`` and ``tau`` are given in sampler
        steps (stored steps times ``thin``).
    burn_in : int, optional
        Discarded steps, recorded as ``burn_in``.

    Returns
    -------
    dict
        ``tau`` (integrated autocorrelation time per parameter, in sampler steps),
        ``steps_over_tau`` (chain length over the largest tau; emcee advises
        at least 50), ``acceptance_mean``/``acceptance_min`` and, for several
        ensembles, ``r_minus_one`` per parameter.
    """
    import emcee

    chain = np.asarray(chain)
    n_steps = chain.shape[0]
    names = list(names) if names is not None else [str(i) for i in range(chain.shape[-1])]
    if n_steps < 2:
        tau = np.full(chain.shape[-1], np.nan)
    else:
        tau = np.asarray(emcee.autocorr.integrated_time(chain, quiet=True), dtype=float)
    out = {
        "names": names,
        "n_steps": int(n_steps) * int(thin),
        "tau": tau * thin,
        "steps_over_tau": float(n_steps / np.nanmax(tau)) if np.any(np.isfinite(tau)) else np.nan,
        "acceptance_mean": float(np.mean(acceptance)),
        "acceptance_min": float(np.min(acceptance)),
    }
    if ensembles > 1:
        blocks = np.array_split(chain, ensembles, axis=1)
        # each ensemble pooled over walkers and steps
        means = np.array([b.reshape(-1, chain.shape[-1]).mean(axis=0) for b in blocks])
        variances = np.array([b.reshape(-1, chain.shape[-1]).var(axis=0, ddof=1) for b in blocks])
        n = blocks[0].shape[0] * blocks[0].shape[1]
        within = variances.mean(axis=0)
        between = n * means.var(axis=0, ddof=1)
        out["r_minus_one"] = np.sqrt(((n - 1) / n * within + between / n) / within) - 1
    if burn_in is not None:
        out["burn_in"] = int(burn_in)
    return out


def format_sampler_diagnostics(diagnostics):
    """One-paragraph summary of :func:`sampler_diagnostics`."""
    tau = diagnostics["tau"]
    if not np.any(np.isfinite(tau)):
        return f"emcee: {diagnostics['n_steps']} stored steps, too few for diagnostics"
    worst = diagnostics["names"][int(np.nanargmax(tau))]
    burn = (f" after {diagnostics['burn_in']} burn-in" if "burn_in" in diagnostics else "")
    text = (f"emcee: {diagnostics['n_steps']} steps{burn}, largest autocorrelation time "
            f"{np.nanmax(tau):.0f} steps ({worst}), steps/tau = {diagnostics['steps_over_tau']:.1f} "
            f"(advised > 50); acceptance mean {diagnostics['acceptance_mean']:.2f}, "
            f"min {diagnostics['acceptance_min']:.2f}")
    if "hull_rejected_fraction" in diagnostics:
        text += f"; {100 * diagnostics['hull_rejected_fraction']:.1f}% of the points outside the training hull"
    if "r_minus_one" in diagnostics:
        r = diagnostics["r_minus_one"]
        text += (f"; R-1 between ensembles max {np.nanmax(r):.3f} "
                 f"({diagnostics['names'][int(np.nanargmax(r))]})")
    return text



def thin_from_tau(tau, n_steps=None, min_steps=0):
    """Thinning for the stored chain: half the shortest autocorrelation time, capped.

    Steps closer than that are nearly copies for every parameter (emcee's
    recommendation), but a long chain then keeps only a few dozen steps per
    walker, too few for smooth contours (2026-12-10: 24 steps after 30k). With
    ``n_steps`` (post-burn-in steps) the thinning keeps at least ``min_steps``
    steps per walker (``mcmc.stored_steps_per_walker``).
    """
    tau = np.asarray(tau, dtype=float)
    tau = tau[np.isfinite(tau)]
    thin = max(1, int(0.5 * tau.min())) if len(tau) else 1
    if n_steps is not None and min_steps:
        thin = min(thin, max(1, int(n_steps) // int(min_steps)))
    return thin


def walkers_for_ranks(nwalkers, n_ranks, minimum, log=print):
    """Number of walkers that keeps every MPI rank busy.

    emcee's stretch move evaluates half of the walkers at a time, shared
    round robin by the ranks: with ``nwalkers / 2`` a multiple of
    ``n_ranks`` every rank evaluates the same number of walkers and none
    waits. Returns the closest such number to ``nwalkers`` that is at least
    ``minimum`` (the emcee minimum, 2 ndim + 1).
    """
    step = 2 * n_ranks
    rounded = max(int(round(nwalkers / step)), 1) * step
    while rounded < minimum:
        rounded += step
    if rounded != nwalkers:
        log(f"using {rounded} walkers instead of {nwalkers}: a multiple of "
            f"2 x {n_ranks} ranks, so every rank evaluates the same number")
    return rounded


class Fitter(object):
    """Manage optimization, sampling, persistence, and derived fit products.

    A fitter owns the unit-cube representation of a
    :class:`~cup1d.likelihood.likelihood.Likelihood` parameter point.  It
    supports scalar and vectorized minimizers, emcee sampling, MPI-aware
    output handling, and restoration of saved runs.
    """

    def __init__(
        self,
        like=None,
        nwalkers=1,
        nsteps=1,
        nburn=0,
        thin=1,
        verbose=False,
        subfolder=None,
        rootdir=None,
        parallel=False,
        explore=False,
        fix_cosmology=False,
        random_seed=None,
        create_output=True,
        walkers_per_parameter=None,
        mpi_ensemble="single",
        backend=True,
        resume=True,
    ):
        """Initialize fitting state for a likelihood and sampling schedule.

        Parameters
        ----------
        like : cup1d.likelihood.likelihood.Likelihood
            Likelihood whose free parameters, prediction, and posterior are
            evaluated by this fitter.
        nwalkers : int, default=1
            Requested emcee walkers, ignored when ``walkers_per_parameter`` is
            given.  Raised to ``2 * ndim + 1`` (with a message) when fewer,
            the minimum of emcee's stretch move.
        nsteps, nburn : int, default=1, 0
            Production and burn-in steps per walker.
        thin : int, default=1
            Chain thinning factor retained in fitter configuration.
        verbose : bool, default=False
            Enable rank-zero progress printing.
        subfolder : str or path-like, optional
            Optional child directory used while creating output products.
        rootdir : str or path-like, optional
            Root directory used to construct the output directory.
        parallel : bool, default=False
            Use the MPI communicator (``cup1d.utils.mpi.get_comm``) and distribute root-rank output metadata.
        explore : bool, default=False
            Enable the fitter's exploratory sampler setting.
        fix_cosmology : bool, default=False
            Record whether cosmological parameters are fixed for downstream
            sampling configuration.
        random_seed : int, optional
            Seed used to create a rank-specific NumPy random generator.
        create_output : bool, default=True
            Create the output directory on rank zero.  Disable when restoring
            an existing result.
        walkers_per_parameter : int, optional
            Walkers per free parameter: ``nwalkers = walkers_per_parameter *
            ndim`` (the configuration's ``mcmc.n_walkers``).
        mpi_ensemble, backend, resume
            Defaults of :meth:`run_sampler`.
        """

        self.parallel = parallel
        self.explore = explore
        self.verbose = verbose

        self.param_dict = param_dict
        self.param_dict_rev = param_dict_rev

        if self.parallel:
            self.comm = get_comm()
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()
        else:
            self.rank = 0
            self.size = 1

        self.fix_cosmology = fix_cosmology
        self.random_seed = random_seed
        self.rng = np.random.default_rng(
            np.random.SeedSequence(random_seed, spawn_key=(self.rank,))
        )

        self.print = create_print_function(self.verbose)

        self.like = like
        # number of free parameters to sample
        self.thin = thin
        self.nburn = nburn
        self.nsteps = nsteps
        self.ndim = len(self.like.free_params)

        if walkers_per_parameter is not None:
            nwalkers = int(walkers_per_parameter) * self.ndim
        if nwalkers < 2 * self.ndim + 1:
            if walkers_per_parameter is not None or nwalkers > 1:
                self.print(f"{nwalkers} walkers are too few for {self.ndim} parameters: "
                           f"using {2 * self.ndim + 1} (the emcee minimum)")
            nwalkers = 2 * self.ndim + 1
        total = inference_setting(getattr(self.like, "args", None), "mcmc", "n_walkers_total")
        if total:
            nwalkers = max(int(total), 2 * self.ndim + 1)
        self.nwalkers = nwalkers
        self.mpi_ensemble = mpi_ensemble
        self.backend = backend
        self.resume = resume
        self.sampler_diagnostics = None

        if self.rank == 0:
            # the numbered chain_N folder is created on first use of
            # save_directory (when something is saved), not here
            self.save_directory = None
            self._pending_chain_folder = (rootdir, subfolder) if create_output else None

            # number of walkers
            # if nwalkers is not None:
            # if nwalkers < 2 * self.ndim:
            #     nwalkers = 2 * self.ndim + 1
            #     self.print(
            #         "nwalkers={} ; ndim={}".format(nwalkers, self.ndim)
            #     )
            # else:
            #     max_walkers = 40 * self.ndim
            #     min_walkers = 2 * self.ndim
            #     nwalkers = max_walkers // self.size + 1
            #     combined_steps = max_walkers * (nsteps + self.nburn)

            #     if nwalkers < min_walkers:
            #         nwalkers = min_walkers
            #         nsteps = (
            #             combined_steps // (nwalkers * self.size) - self.nburn
            #         )

            for irank in range(1, self.size):
                # self.comm.send(nsteps, dest=irank, tag=irank * 11)
                # self.comm.send(nwalkers, dest=irank, tag=irank * 13)
                self.comm.send(self.save_directory, dest=irank, tag=irank * 15)

        else:
            # nsteps = self.comm.recv(source=0, tag=self.rank * 11)
            # nwalkers = self.comm.recv(source=0, tag=self.rank * 13)
            self.save_directory = self.comm.recv(source=0, tag=self.rank * 15)

        # self.print(
        #     "rank", self.rank, "nwalkers", self.nwalkers, "nsteps", self.nsteps
        # )

        # the walkers and steps actually used are printed when the chain starts
        # ("Running MCMC with ..."), after any command-line or GPU override

        ## Set up list of parameter names in tex format for plotting
        self.paramstrings = [param_dict[name] for name in self.like.free_params]

        # when running on simulated data, we can store true cosmo values
        self.set_truth()

        # Figure out what extra information will be provided as blobs
        self.blob_names = [name for name, _ in self.like.theory.get_blobs_dtype()]
        self.blobs_dtype = float
        self.mle = None

    def initial_parameters(self):
        """Return independent named initial parameter definitions.

        Each entry contains the current physical ``value`` and its prior
        bounds, so it is suitable for display or user edits without mutating
        the likelihood's own parameter definitions.
        """

        return copy.deepcopy(self.like.free_params)

    def initial_parameters_from_results(self, result_path):
        """Initial parameter definitions at the best fit of a saved result.

        The saved unit-cube best fit is mapped to the current priors and
        otypes (as :meth:`restore_results`); parameters the result does not
        have keep their current initial value.

        Parameters
        ----------
        result_path : str or path-like
            ``minimizer_results.npy`` or ``sampler_results.npy`` of an
            earlier fit with the same configuration.

        Returns
        -------
        dict
            As :meth:`initial_parameters`.
        """
        payload = np.load(result_path, allow_pickle=True).item()
        saved_names = list(payload.get("parameter_names") or [])
        cube = np.asarray(payload["fit"]["mle_cube"], dtype=float)
        names = list(self.like.free_param_names)
        pars = self.initial_parameters()
        if saved_names == names:
            conversions = self._otype_conversions(payload)
            changed = self._changed_parameters(payload, conversions)
            cube = self._convert_saved_cube(cube, payload, conversions, changed, clip=True)
            for name, value in self.parameters_from_sampling_point(cube).items():
                pars[name]["value"] = value
            return pars
        # another parameter set: copy the common ones through their saved bounds, converted to the
        # configured otype (2026-12-18: without the conversion, square amplitudes of a two-node fit were
        # clipped to the upper bound of the one-node log/exp_soft model)
        bounds = payload.get("parameter_bounds") or {}
        saved_otypes = payload.get("parameter_otypes") or {}
        current_otypes = parameter_otypes(self.like.args, names)
        for ind, name in enumerate(saved_names):
            if name in pars and name in bounds:
                low, high = bounds[name]
                value = low + cube[ind] * (high - low)
                old = saved_otypes.get(name) or legacy_otype(split_string(name)[0])
                new = current_otypes.get(name)
                if old is not None and new is not None and old != new:
                    value = convert_otype(
                        value, old, new, floor=pars[name]["min_value"],
                        from_soft_floor=float(np.exp(low)) if old == "exp_soft" else None,
                        to_soft_floor=float(np.exp(pars[name]["min_value"])) if new == "exp_soft" else None,
                    )
                pars[name]["value"] = float(np.clip(
                    value, pars[name]["min_value"], pars[name]["max_value"]))
        return pars

    def _cube_from_point(self, point=None):
        """Convert named physical values to unit-cube optimizer coordinates.

        Parameters
        ----------
        point : mapping, optional
            Physical values keyed by free-parameter name.  Missing values use
            the parameter definitions' current values.

        Returns
        -------
        ndarray
            One unit-cube coordinate per free likelihood parameter.
        """

        return parameter_space.values_to_cube(self.like.free_params, point)

    def _point_from_cube(self, cube):
        """Convert unit-cube optimizer coordinates to a named physical point.

        Parameters
        ----------
        cube : array-like
            Unit-cube coordinates ordered as ``like.free_params``.

        Returns
        -------
        dict
            Physical parameter values keyed by free-parameter name.
        """

        values = parameter_space.values_from_cube(self.like.free_params, cube)
        return parameter_space.point_from_values(self.like.free_params, values)

    def point_to_unit_cube(self, point):
        """Normalize a named physical point to unit-cube coordinates.

        Parameters
        ----------
        point : mapping
            Physical values keyed by free-parameter name.

        Returns
        -------
        ndarray
            Coordinates ordered as ``like.free_params``.
        """

        return self._cube_from_point(point)

    def sampling_point_from_parameters(self, parameters=None):
        """Return unit-cube coordinates for physical parameter values.

        Parameters
        ----------
        parameters : mapping, optional
            Physical values keyed by free-parameter name.  Missing values use
            parameter-definition defaults.

        Returns
        -------
        ndarray
            Unit-cube coordinates, ordered as ``like.free_params``.
        """

        return self._cube_from_point(parameters)

    def point_from_chain_row(self, cube):
        """Return named physical values for one unit-cube chain row.

        Parameters
        ----------
        cube : array-like
            One chain row in free-parameter order.

        Returns
        -------
        dict
            Physical values keyed by free-parameter name.
        """

        return self._point_from_cube(cube)

    def parameters_from_sampling_point(self, values):
        """Convert one unit-cube point to physical scalar values.

        Parameters
        ----------
        values : array-like
            Unit-cube coordinates ordered as ``like.free_params``.

        Returns
        -------
        dict
            Physical scalar values keyed by free-parameter name.
        """

        return parameter_space.values_from_cube(self.like.free_params, values)

    def parameters_from_sampling_points(self, values):
        """Convert a batch of unit-cube points to columnar physical arrays.

        Parameters
        ----------
        values : array-like
            Array of unit-cube coordinates with one trailing coordinate per
            free parameter.

        Returns
        -------
        dict
            Mapping from parameter name to arrays of shape ``(n_batch,)``.
        """

        return parameter_space.values_from_cube_batch(self.like.free_params, values)

    def value_in_cube(self, name, value=None):
        """Convert one physical parameter value to its unit-cube coordinate.

        Parameters
        ----------
        name : str
            Free-parameter name.
        value : float, optional
            Physical value.  If omitted, use the parameter definition's
            current value.

        Returns
        -------
        float
            Corresponding unit-cube coordinate.
        """
        return parameter_space.value_in_cube(self.like.free_params, name, value)

    def value_from_cube(self, name, value):
        """Convert one unit-cube coordinate to its physical value.

        Parameters
        ----------
        name : str
            Free-parameter name.
        value : float
            Unit-cube coordinate.

        Returns
        -------
        float
            Physical parameter value.
        """
        return parameter_space.value_from_cube(self.like.free_params, name, value)

    def error_from_cube(self, name, error):
        """Convert a unit-cube uncertainty to physical parameter units.

        Parameters
        ----------
        name : str
            Free-parameter name.
        error : float
            Uncertainty expressed in the unit-cube coordinate.

        Returns
        -------
        float
            Uncertainty expressed in the parameter's physical coordinate.
        """
        return parameter_space.error_from_cube(self.like.free_params, name, error)

    def get_mle_value(self, name):
        """Return one best-fit physical or derived value.

        Parameters
        ----------
        name : str
            Free-parameter name stored in ``mle`` or derived cosmology name
            stored in ``mle_cosmo``.

        Returns
        -------
        float
            Best-fit value in physical units.
        """

        if name in self.mle:
            return self.mle[name]["value"]
        return self.mle_cosmo[name]

    def best_fit_star(self, blinded=True):
        """Compressed cosmology of the best fit: the one place to get it unblinded.

        Parameters
        ----------
        blinded : bool, default=True
            Keep the blinding offsets (as in ``mle_cosmo``) or remove them.

        Returns
        -------
        cup1d.utils.blinding.StarValues
            ``Delta2_star``, ``n_star`` and ``alpha_star``, labelled as blinded
            or true. Unblinding the true values raises ValueError.
        """
        return self.mle_cosmo.copy() if blinded else self.like.blind.unblind(self.mle_cosmo)

    def get_mle_latex(self):
        """Return best-fit free-parameter values keyed by LaTeX labels.

        Returns
        -------
        dict
            Mapping from the plotting label in ``param_dict`` (or the
            parameter name when absent) to the best-fit physical value.
        """

        return {
            self.param_dict.get(name, name): parameter["value"]
            for name, parameter in self.mle.items()
        }

    def get_truth_latex(self):
        """Return simulation-truth values keyed by LaTeX labels.

        Returns
        -------
        dict or None
            Mapping from plotting labels to truth values, or ``None`` when
            the likelihood does not provide a synthetic-data truth.
        """

        if self.truth is None:
            return None
        return {
            self.param_dict.get(name, name): value for name, value in self.truth.items()
        }

    def training_hull_report(self, cube):
        """Text: whether the emulator inputs at ``cube`` are inside the training hull."""
        like = self.like
        if not like.theory.use_hull:
            return "training hull: not checked (use_hull: false)"
        like._emulator_inputs_per_dataset(self.parameters_from_sampling_point(cube))
        z_union = like._union_emulator_grid()[0]
        violations = like.theory.hull_violations(z_union, like._union_emulator_call)
        if not violations:
            return "training hull: the emulator inputs are inside"
        pairs = "; ".join(f"{a}-{b} at z = {', '.join(map(str, z))}" for a, b, z in violations)
        return f"training hull: OUTSIDE (the emulator extrapolates) in {pairs}"

    def near_prior_bounds(self, cube=None, fraction=0.02, text=False):
        """Parameters close to a flat-prior edge at a point (default: the MLE).

        Parameters
        ----------
        cube : array-like, optional
            Unit-cube point; ``mle_cube`` if omitted.
        fraction : float, default=0.02
            Maximum distance to an edge, as a fraction of the prior range.
        text : bool, default=False
            Return the formatted report instead of the rows.

        Returns
        -------
        list of dict or str
            As :func:`cup1d.likelihood.parameter.near_prior_bounds`.
        """
        cube = self.mle_cube if cube is None else cube
        values = self.parameters_from_sampling_point(cube)
        bounds = {name: (p["min_value"], p["max_value"]) for name, p in self.like.free_params.items()}
        rows = parameter_space.near_prior_bounds(values, bounds, fraction=fraction)
        return parameter_space.format_near_prior_bounds(rows, fraction) if text else rows

    def _gauss_newton_hessian(self, hessian_step, zmask=None):
        """Approximate unit-cube posterior curvature from model derivatives.

        Parameters
        ----------
        hessian_step : float
            Maximum central- or one-sided-difference displacement in the
            transformed coordinate used for each parameter.
        zmask : array-like, optional
            Redshifts retained while forming the prediction vector.

        Returns
        -------
        ndarray
            Gauss--Newton curvature matrix with Gaussian-prior curvature
            included when the likelihood defines such priors.

        Notes
        -----
        Parameters tagged with ``hessian_transform='exp'`` are differentiated
        in physical amplitude coordinates and scaled back to the unit cube.
        """

        compiled = getattr(self, "compiled_residuals", None)
        if compiled is not None and zmask is None:
            # JAX backend: exact model Jacobian in cube coordinates, same (joint) blocks
            from cup1d.numerics.minimize import gauss_newton_hessian

            return gauss_newton_hessian(self, compiled)
        parameters = list(self.like.free_params.values())
        exponential = np.asarray(
            [parameter.get("hessian_transform") == "exp" for parameter in parameters]
        )
        hessian_point = self.mle_cube.copy()
        amplitude_min = np.exp([parameter["min_value"] for parameter in parameters])
        amplitude_max = np.exp([parameter["max_value"] for parameter in parameters])
        log_width = np.asarray(
            [
                parameter["max_value"] - parameter["min_value"]
                for parameter in parameters
            ]
        )
        amplitude_range = amplitude_max - amplitude_min
        if np.any(exponential):
            log_values = np.asarray(
                [
                    parameter_space.value_from_cube(self.like.free_params, name, value)
                    for name, value in zip(self.like.free_params, self.mle_cube)
                ]
            )
            hessian_point[exponential] = (
                np.exp(log_values[exponential]) - amplitude_min[exponential]
            ) / amplitude_range[exponential]

        def hessian_to_cube(point):
            """Map mixed Hessian coordinates back to the fitter's unit cube.

            Parameters
            ----------
            point : ndarray
                Coordinate vector in which exponential parameters are stored
                as normalized physical amplitudes.

            Returns
            -------
            ndarray
                Unit-cube vector accepted by likelihood evaluation.
            """
            cube = np.asarray(point).copy()
            amplitudes = amplitude_min[exponential] + (
                point[exponential] * amplitude_range[exponential]
            )
            cube[exponential] = (
                np.log(amplitudes)
                - np.asarray([parameter["min_value"] for parameter in parameters])[
                    exponential
                ]
            ) / log_width[exponential]
            return cube

        # d(hessian coordinate)/d(cube): for exponential parameters the
        # Hessian coordinate is h = (a - a_min) / a_range with a = exp(x) and
        # x = x_min + cube * log_width, so dh/dcube = a * log_width / a_range.
        # The cube Hessian is H_cube = H_h * outer(dh/dcube, dh/dcube).
        cube_scale = np.ones(self.ndim)
        if np.any(exponential):
            amplitudes = amplitude_min[exponential] + (
                hessian_point[exponential] * amplitude_range[exponential]
            )
            cube_scale[exponential] = (
                log_width[exponential] * amplitudes / amplitude_range[exponential]
            )

        from cup1d.inference.curvature import p1d_gauss_newton

        def predict(point):
            """Rebinned P1D at a point of the Hessian coordinates."""
            parameters = self.parameters_from_sampling_point(hessian_to_cube(point))
            # no training-hull check: a best fit near the hull edge has
            # finite-difference steps just outside it, where the emulator is
            # smooth (only the model derivatives are needed here)
            result = self.like.get_p1d_kms(parameters, apply_hull=False)
            if result is None:
                raise ValueError("cannot estimate errors: a finite-difference step is "
                                 "rejected by the star priors")
            return result[0]

        # J^T C^-1 J with the covariance blocks the likelihood uses (the joint
        # covariance of correlated data sets, else the full covariance of a data set)
        hessian = p1d_gauss_newton(self.like, predict, hessian_point, hessian_step, zmask=zmask)
        hessian = hessian * np.outer(cube_scale, cube_scale)
        priors = self.like.Gauss_priors
        if priors is not None:
            scales = np.asarray(
                [
                    parameter["max_value"] - parameter["min_value"]
                    for parameter in self.like.free_params.values()
                ]
            )
            hessian += np.diag((scales / priors) ** 2)
        return hessian

    def estimate_mle_errors(
        self,
        hessian_step=None,
        zmask=None,
        method=None,
        flat_prior_curvature=None,
    ):
        """Estimate local MLE errors from the negative-log-posterior Hessian.

        Parameters
        ----------
        hessian_step : float, optional
            Finite-difference displacement (unit cube) used for curvature
            derivatives; default ``errors.step`` of the configuration (1e-4).
        zmask : array-like, optional
            Redshifts retained in likelihood and Gauss--Newton calculations.
        method : {'auto', 'exact', 'gauss_newton', 'finite_difference', 'hybrid'}, optional
            Curvature estimator; default ``errors.method`` of the
            configuration (``auto``). ``'auto'``: ``'exact'`` with the JAX
            backend (and no zmask), ``'gauss_newton'`` otherwise.
            ``'exact'`` (JAX backend only): the exact Hessian of ``-ln P``
            by automatic differentiation, and the exact Jacobian of the star
            parameters. ``'gauss_newton'`` is the NumPy fallback;
            ``'hybrid'`` replaces its cosmology rows with finite-difference
            rows.
        flat_prior_curvature : bool, optional
            Default ``errors.flat_prior_curvature`` of the configuration (true).
            Add the flat priors as Gaussians of the same variance (width**2 /
            12, i.e. curvature 12 in unit-cube coordinates). A Gaussian
            approximation cannot truncate at prior edges; without this, data-
            unconstrained directions (many IGM parameters in DR1) extend far
            beyond their priors and inflate the cosmology errors by a factor
            ~3 (sigma(Delta2_star) 0.10 instead of 0.035 for DR1, whose
            posterior gives 0.032). ``False`` gives the likelihood-only
            curvature.

        Returns
        -------
        dict
            Marginalized physical uncertainties keyed by free-parameter name.
            Unidentified null-mode components are reported as ``np.inf``.

        Raises
        ------
        ValueError
            If no MLE is available, the step is non-positive, the method is
            unknown, or the estimated curvature is non-finite or not locally
            positive semidefinite.

        Notes
        -----
        The covariance is evaluated in the unit cube and propagated to
        physical likelihood parameters and compressed linear-power parameters.
        The method stores the curvature, covariance, rank, null modes, and
        compressed-cosmology covariance as ``mle_*`` attributes.
        """

        args = getattr(getattr(self, "like", None), "args", None)
        if hessian_step is None:
            hessian_step = inference_setting(args, "errors", "step")
        if method is None:
            method = inference_setting(args, "errors", "method")
        if flat_prior_curvature is None:
            flat_prior_curvature = inference_setting(args, "errors", "flat_prior_curvature")
        if not hasattr(self, "mle_cube"):
            raise ValueError("run a minimizer or set an MLE before estimating errors")
        if hessian_step <= 0:
            raise ValueError("hessian_step must be positive")
        if method == "auto":
            has_jax = getattr(self, "compiled_residuals", None) is not None
            method = "exact" if has_jax and zmask is None else "gauss_newton"

        if method == "finite_difference":
            objective = lambda point: self.minus_log_prob(point, zmask=zmask)
            hessian = get_hessian(objective, self.mle_cube, hh=hessian_step)
        elif method == "gauss_newton":
            hessian = self._gauss_newton_hessian(hessian_step, zmask=zmask)
        elif method == "exact":
            compiled = getattr(self, "compiled_residuals", None)
            if compiled is None or zmask is not None:
                raise ValueError("method 'exact' needs the JAX backend (and no zmask)")
            hessian = compiled.hessian(self.mle_cube)
        elif method == "hybrid":
            hessian = self._gauss_newton_hessian(hessian_step, zmask=zmask)
            cosmology_names = set(COSMOLOGY_PARAMETERS)
            indices = [
                index
                for index, name in enumerate(self.like.free_params)
                if name in cosmology_names
            ]
            objective = lambda point: self.minus_log_prob(point, zmask=zmask)
            exact_rows = get_hessian_rows(
                objective, self.mle_cube, indices, hh=hessian_step
            )
            hessian[indices, :] = exact_rows[indices, :]
            hessian[:, indices] = exact_rows[indices, :].T
        else:
            raise ValueError(
                "method must be 'auto', 'exact', 'gauss_newton', 'finite_difference' or 'hybrid'"
            )
        hessian = 0.5 * (hessian + hessian.T)
        if flat_prior_curvature:
            from cup1d.inference.curvature import FLAT_PRIOR_CURVATURE

            # uniform prior on [0, 1] in the cube: variance 1/12
            hessian = hessian + FLAT_PRIOR_CURVATURE * np.eye(self.ndim)
        eigenvalues, eigenvectors = np.linalg.eigh(hessian)
        if not np.all(np.isfinite(eigenvalues)):
            raise ValueError(f"{method} curvature contains non-finite values")
        curvature_scale = max(1.0, np.max(np.abs(eigenvalues)))
        # Distinguish numerical null modes from physically weak directions.
        # The latter matter here: nuisance parameters at a hard prior boundary
        # may vary inward and must remain marginalized in cosmology errors.
        tolerance = np.finfo(float).eps * max(self.ndim, 1) * curvature_scale
        if np.min(eigenvalues) < -tolerance:
            raise ValueError(
                f"{method} curvature has a negative eigenvalue "
                f"({np.min(eigenvalues):.3e}); the MLE is not locally convex."
            )
        null_modes = eigenvalues <= tolerance
        inverse_eigenvalues = np.zeros_like(eigenvalues)
        inverse_eigenvalues[~null_modes] = 1.0 / eigenvalues[~null_modes]

        self.mle_error_method = method
        self.mle_flat_prior_curvature = bool(flat_prior_curvature)
        self.mle_hessian = hessian
        self.mle_hessian_rank = int(np.count_nonzero(~null_modes))
        self.mle_covariance_cube = (eigenvectors * inverse_eigenvalues) @ eigenvectors.T
        self.mle_null_modes = eigenvectors[:, null_modes]
        scales = np.asarray(
            [
                parameter["max_value"] - parameter["min_value"]
                for parameter in self.like.free_params.values()
            ]
        )
        self.mle_covariance = self.mle_covariance_cube * np.outer(scales, scales)
        null_weight = np.sum(self.mle_null_modes**2, axis=1)
        self.mle_errors = {
            name: (
                np.inf
                if null_weight[index] > 1.0e-10
                else np.sqrt(self.mle_covariance[index, index])
            )
            for index, name in enumerate(self.like.free_params)
        }

        def star_parameters(point):
            """Return compressed linear-power parameters at one cube point.

            Parameters
            ----------
            point : array-like
                Unit-cube free-parameter coordinates.

            Returns
            -------
            ndarray
                ``Delta2_star``, ``n_star``, and ``alpha_star`` in that order.
            """
            parameters = self.parameters_from_sampling_point(point)
            return np.asarray(self.like.theory.get_star_params_for_parameters(parameters))

        from cup1d.inference.curvature import difference_step

        central_star = star_parameters(self.mle_cube)
        jacobian = np.zeros((3, self.ndim))
        cosmology_names = set(COSMOLOGY_PARAMETERS)
        compiled = getattr(self, "compiled_residuals", None)
        if compiled is not None and zmask is None:
            # exact derivatives (JAX); alpha_star stays 0 unless the running is free
            exact = compiled.star_jacobian(self.mle_cube)
            jacobian[: exact.shape[0]] = exact
            cosmology_names = set()  # skip the finite differences below
        for index, name in enumerate(self.like.free_params):
            if name not in cosmology_names:
                continue
            step = difference_step(self.mle_cube[index], hessian_step)
            direction = np.zeros(self.ndim)
            direction[index] = step
            if step == hessian_step and self.mle_cube[index] - step >= 0.0:
                jacobian[:, index] = (
                    star_parameters(self.mle_cube + direction)
                    - star_parameters(self.mle_cube - direction)
                ) / (2 * step)
            else:
                jacobian[:, index] = (
                    star_parameters(self.mle_cube + direction) - central_star
                ) / step

        # Null nuisance modes are handled by the pseudoinverse above. Their
        # numerical projections onto cosmology after a coordinate transform do
        # not by themselves invalidate the finite identifiable-subspace error.

        self.mle_cosmo_covariance = jacobian @ self.mle_covariance_cube @ jacobian.T
        errors = np.sqrt(np.diag(self.mle_cosmo_covariance))
        # With fixed cosmology no free parameter moves the compressed
        # parameters: their errors are exactly zero and the correlation is
        # undefined (NaN), rather than a 0/0 division.
        scale = np.outer(errors, errors)
        self.mle_cosmo_correlation = np.full_like(scale, np.nan)
        np.divide(
            self.mle_cosmo_covariance,
            scale,
            out=self.mle_cosmo_correlation,
            where=scale > 0,
        )
        if not np.any(errors > 0):
            self.print(
                "No free cosmological parameters: compressed-cosmology "
                "errors are zero"
            )
        cosmo_names = ("Delta2_star", "n_star", "alpha_star")
        self.mle_cosmo_errors = {
            name: errors[index] for index, name in enumerate(cosmo_names)
        }
        return self.mle_errors

    def _cube_from_input(self, point_or_cube):
        """Unit-cube coordinates (free-parameter order) of named physical values or a unit-cube array."""
        if isinstance(point_or_cube, Mapping):
            values = parameter_space.values_from_point(self.like.free_params, point_or_cube)
            return np.array([self.value_in_cube(name, values[name]) for name in self.like.free_params], dtype=float)
        return np.asarray(point_or_cube, dtype=float)

    def _values_from_input(self, point_or_cube):
        """Normalize public points or unit-cube arrays to physical values.

        Parameters
        ----------
        point_or_cube : mapping or array-like
            Named physical values or unit-cube coordinates in free-parameter
            order.

        Returns
        -------
        dict
            Physical parameter values keyed by free-parameter name.
        """

        if isinstance(point_or_cube, Mapping):
            return parameter_space.values_from_point(
                self.like.free_params, point_or_cube
            )
        return self.parameters_from_sampling_point(point_or_cube)

    def get_chi2(self, point_or_cube, **kwargs):
        """Evaluate likelihood chi-squared from physical values or a cube point.

        Parameters
        ----------
        point_or_cube : mapping or array-like
            Named physical values or unit-cube coordinates.
        **kwargs
            Keyword arguments forwarded to ``like.get_chi2``.

        Returns
        -------
        float
            Likelihood chi-squared.
        """

        if self._jax_marginal() and not any(v is not None for v in kwargs.values()):
            _, chi2, support = self.compiled_residuals.log_posterior(self._cube_from_input(point_or_cube))
            return chi2 if support else np.inf
        return self.like.get_chi2(self._values_from_input(point_or_cube), **kwargs)

    def _jax_marginal(self):
        """JAX backend with analytic marginalization: single-point posteriors go through the compiled likelihood
        (``-2 ln L_marg``), the NumPy one does not marginalize over the joint DESI x hires covariance."""
        return (getattr(self, "compiled_residuals", None) is not None
                and bool(getattr(self.like, "marg_names", None)))

    def log_prob(self, point_or_cube, **kwargs):
        """Evaluate log posterior from physical values or a cube point.

        Parameters
        ----------
        point_or_cube : mapping or array-like
            Named physical values or unit-cube coordinates.
        **kwargs
            Keyword arguments forwarded to ``like.log_prob``.

        Returns
        -------
        float
            Log posterior, including configured priors.
        """

        if self._jax_marginal() and not any(v is not None for v in kwargs.values()):
            return self.compiled_residuals.log_posterior(self._cube_from_input(point_or_cube))[0]
        return self.like.log_prob(self._values_from_input(point_or_cube), **kwargs)

    def log_prob_and_blobs(self, point_or_cube, **kwargs):
        """Evaluate log posterior and auxiliary blobs at one parameter point.

        Parameters
        ----------
        point_or_cube : mapping or array-like
            Named physical values or unit-cube coordinates.
        **kwargs
            Keyword arguments forwarded to ``like.log_prob_and_blobs``.

        Returns
        -------
        tuple
            Log posterior and the likelihood-defined sampler blobs.
        """

        if self._jax_marginal() and not any(v is not None for v in kwargs.values()):
            return self._jax_log_prob_and_blobs_batch(self._cube_from_input(point_or_cube)[None])[0]
        return self.like.log_prob_and_blobs(
            self._values_from_input(point_or_cube), **kwargs
        )

    def log_prob_and_blobs_batch(self, values, **kwargs):
        """Evaluate posterior and blobs for a batch of unit-cube points.

        Parameters
        ----------
        values : array-like
            Two-dimensional array with shape ``(n_batch, ndim)``.
        **kwargs
            Keyword arguments forwarded to the batched likelihood method.

        Returns
        -------
        tuple
            Batched log posterior and likelihood-defined blobs.

        Raises
        ------
        ValueError
            If ``values`` is not a two-dimensional array with ``ndim``
            coordinates in its second dimension.
        """

        values = np.asarray(values)
        if values.ndim != 2 or values.shape[1] != self.ndim:
            raise ValueError(
                f"expected sampling points with shape (n, {self.ndim}); "
                f"got {values.shape}"
            )
        if self._jax_marginal() and not any(v is not None for v in kwargs.values()):
            return self._jax_log_prob_and_blobs_batch(values)
        parameters = self.parameters_from_sampling_points(values)
        return self.like.log_prob_and_blobs_batch(parameters, **kwargs)

    def minus_log_prob(self, values, zmask=None, ind_fix=None, pfix=None):
        """Evaluate negative log posterior, optionally fixing one coordinate.

        Parameters
        ----------
        values : array-like
            Unit-cube coordinates.
        zmask : array-like, optional
            Redshift mask forwarded to posterior evaluation.
        ind_fix : int, optional
            Coordinate index replaced before evaluation.
        pfix : float, optional
            Replacement unit-cube value used with ``ind_fix``.

        Returns
        -------
        float
            Negative log posterior.
        """

        values = np.asarray(values).copy()
        if ind_fix is not None:
            values[ind_fix] = pfix
        return -self.log_prob(values, zmask=zmask)

    def set_truth(self):
        """Store synthetic-data truth in canonical parameter-name form.

        Returns
        -------
        None
            Sets ``truth`` to a copied ``like_params`` dictionary for
            synthetic data, or to ``None`` when fitting observations.
        """

        # likelihood contains true parameters, but not in latex names
        like_truth = self.like.truth

        # when running on data, we do not know the truth
        if like_truth is None:
            self.truth = None
            return

        # Keep persisted truth keyed by canonical parameter names.
        self.truth = dict(like_truth["like_params"])
        # chi2 at the truth (NaN when a coefficient is not comparable): ~0
        # for a noiseless forecast, the emulator error budget for a mock
        point = {name: self.truth[name] for name in self.like.free_param_names}
        if not np.all(np.isfinite(list(point.values()))):
            self.truth_chi2 = np.nan
        elif getattr(self.like, "marg_names", None):
            # analytic marginalization: only the compiled likelihood can evaluate it, the chi2 at the truth is set
            # when the JAX backend is built (set_numerical_backend)
            self.truth_chi2 = np.nan
            if getattr(self, "compiled_residuals", None) is None:
                return
            self.truth_chi2 = float(self.get_chi2(point))
        else:
            self.truth_chi2 = float(self.like.get_chi2(parameters=point))
        self.print(f"chi2 at the truth: {self.truth_chi2:.4g}"
                   + (" (-2 ln L_marg)" if getattr(self.like, "marg_names", None) else ""))

    def run_sampler(
        self,
        pini=None,
        log_func=None,
        zmask=None,
        vectorize=None,
        mpi_ensemble=None,
        backend=None,
        resume=None,
    ):
        """Run emcee burn-in and production steps from an initial point.

        Parameters
        ----------
        pini : mapping or array-like, optional
            Named physical initial values or one unit-cube initial point.
            When omitted, walker initialization uses parameter defaults.
        log_func : callable, optional
            Custom emcee log-probability callable.  Supplying one disables
            the built-in batched-likelihood selection.
        zmask : array-like, optional
            Redshifts forwarded to the selected log-probability callable.
        vectorize : bool, optional
            Batch the default likelihood across walkers.  When omitted, use
            ``self.like.theory.emulator.batches`` (true for the LaCE GP,
            false for ForestFlow).
        mpi_ensemble : {"single", "independent"}, optional
            With MPI: one ensemble whose walkers are evaluated by all ranks
            (rank 0 runs emcee and scatters each batch of walkers), or one
            independent ensemble per rank, concatenated at the end. Default:
            :attr:`mpi_ensemble`.
        backend : bool, optional
            Write the chain to ``emcee_chain.h5`` (``emcee_chain_rank<r>.h5``
            for independent ensembles) as it runs. Default: :attr:`backend`.
        resume : bool, optional
            Continue the run stored in an existing backend file of the same
            shape instead of starting again. Default: :attr:`resume`.

        Returns
        -------
        emcee.EnsembleSampler or None
            The sampler of this rank (``None`` on worker ranks of a single
            ensemble). On rank zero, the chains, blobs, log probabilities,
            the MAP-derived MLE and :attr:`sampler_diagnostics` are stored.

        Notes
        -----
        Blinding is applied only to stored derived-star blobs, after the MLE
        is selected.
        """

        import emcee

        if isinstance(pini, Mapping):
            pini = self.sampling_point_from_parameters(pini)
        mpi_ensemble = self.mpi_ensemble if mpi_ensemble is None else mpi_ensemble
        backend = self.backend if backend is None else backend
        resume = self.resume if resume is None else resume
        if mpi_ensemble not in ("single", "independent"):
            raise ValueError("mpi_ensemble must be 'single' or 'independent'")
        if vectorize is None:
            vectorize = self.like.theory.emulator.batches
        use_vectorized = vectorize and log_func is None
        # emcee samples the log posterior only: the derived quantities (star
        # parameters, emulator inputs, Arinyo coefficients) are computed for the
        # stored samples at the end (cup1d.inference.derived)
        blobs_dtype = None
        if log_func is None and zmask is None and getattr(self, "compiled_residuals", None) is not None:
            # JAX backend: compiled batch posterior, always vectorized
            use_vectorized = True
            _log_func = self._jax_log_prob_batch
        elif log_func is None:
            if use_vectorized:
                def _log_func(values, **kwargs):
                    return np.array([row[0] for row in self.log_prob_and_blobs_batch(values, **kwargs)])
            else:
                def _log_func(value, **kwargs):
                    return self.log_prob_and_blobs(value, **kwargs)[0]
        else:
            _log_func = log_func
            blobs_dtype = self.blobs_dtype
        if zmask is not None:
            local_func = lambda x: _log_func(x, zmask=zmask)
        else:
            local_func = _log_func

        single = self.parallel and self.size > 1 and mpi_ensemble == "single"
        # walker evaluations done by this rank (MPI check printed at the end)
        self._n_evaluated = 0
        if single and self.rank != 0:
            # worker: evaluate the walkers rank 0 sends until it is done
            self._serve_walkers(local_func, use_vectorized)
            self.comm.gather((processor_name(), self._n_evaluated), root=0)
            return None
        if single:
            log_func, vectorized = self._distributed_log_prob(local_func, use_vectorized), True
        else:
            log_func, vectorized = local_func, use_vectorized

        storage = None
        if backend and self.save_directory is not None:
            name = "emcee_chain.h5" if (single or self.size == 1) else f"emcee_chain_rank{self.rank}.h5"
            # steps kept in memory and written every mcmc.h5_flush_every (emcee writes every
            # step, ~30-55 ms per step on $SCRATCH: cup1d.inference.emcee_backend)
            from cup1d.inference.emcee_backend import BufferedHDFBackend

            flush_every = int(inference_setting(getattr(self.like, "args", None), "mcmc",
                                                "h5_flush_every") or 1)
            storage = BufferedHDFBackend(str(Path(self.save_directory) / name), flush_every=flush_every)
        total = self.nburn + self.nsteps
        done = 0
        resuming = (storage is not None and resume and storage.initialized
                    and storage.iteration > 0 and storage.shape[1] == self.ndim)
        if resuming:
            # an existing chain always continues, with its own walkers (move
            # the file aside to start again)
            if storage.shape[0] != self.nwalkers:
                self.print(f"continuing with the {storage.shape[0]} walkers of the stored chain "
                           f"(not {self.nwalkers})")
                self.nwalkers = storage.shape[0]
            done = storage.iteration
            p0 = storage.get_last_sample()  # continue from the stored state
            self.print(f"resuming the chain in {storage.filename} after {done} steps")
        else:
            gpu_walkers = self._gpu_walkers()
            if gpu_walkers and gpu_walkers != self.nwalkers:
                gpu_walkers = max(gpu_walkers, 2 * self.ndim + 1)  # emcee minimum
                self.print(f"JAX on a GPU: {gpu_walkers} walkers (mcmc.n_walkers_gpu) instead of "
                           f"{self.nwalkers}")
                self.nwalkers = gpu_walkers
            if single:
                self.nwalkers = walkers_for_ranks(self.nwalkers, self.size, 2 * self.ndim + 1,
                                                  log=self.print)
            p0 = self.get_initial_walkers(pini=pini)
            if storage is not None:
                storage.reset(self.nwalkers, self.ndim)
        convergence = self._convergence_settings(single)
        moves = str(inference_setting(getattr(self.like, "args", None), "mcmc", "moves")).lower()
        if moves == "stretch":
            emcee_moves = None  # emcee's default StretchMove
        elif moves == "de":
            # pure DEMove: emcee 3.1.6's DESnookerMove does not sample the target
            # (half the Metropolis factor; 53-d Gaussian test, lessons_learned.md)
            emcee_moves = [(emcee.moves.DEMove(), 1.0)]
        else:
            raise ValueError(f"mcmc.moves must be 'stretch' or 'de', not {moves!r}")
        sampler = emcee.EnsembleSampler(
            self.nwalkers, self.ndim, log_func, blobs_dtype=blobs_dtype,
            vectorize=vectorized, backend=storage, moves=emcee_moves,
        )
        if moves != "stretch":
            self.print(f"emcee moves: {moves}")
        self._seed_sampler(sampler)
        if resuming and convergence and convergence["target"] and done >= convergence["first_check"]:
            # tau of the stored chain: the first check after the restart can
            # already compare with it (otherwise it needs a check more)
            discard = max(self.nburn, done // 2)
            if done - discard >= 2 * self.thin:
                convergence["previous"] = np.asarray(
                    sampler.get_autocorr_time(discard=discard, thin=self.thin, tol=0))
                self.print(f"stored chain: largest autocorrelation time "
                           f"{np.nanmax(convergence['previous']):.0f} steps (second half)")
        self.print(
            f"Running MCMC with {self.nwalkers} walkers, {self.ndim} dimensions, "
            f"{'at most ' if convergence else ''}{self.nsteps} steps and {self.nburn} burn-in"
            + (f", walkers evaluated by {self.size} ranks" if single else "")
            + (f", {self.size} independent ensembles" if self.parallel and not single and self.size > 1 else "")
        )
        progress_every = int(inference_setting(getattr(self.like, "args", None), "mcmc",
                                               "progress_every") or 0)
        last_time, last_step = time.time(), sampler.iteration
        # Slurm sends SIGTERM at the time limit: turn it into an exception so the
        # finally below writes the buffered steps before the job is killed
        import signal
        import threading

        previous_handler = None
        if storage is not None and threading.current_thread() is threading.main_thread():
            def _terminate(signum, frame):
                raise SystemExit(f"signal {signum}: writing the buffered chain and stopping")

            previous_handler = signal.signal(signal.SIGTERM, _terminate)
        try:
            for _ in sampler.sample(p0, iterations=max(total - done, 0),
                                    skip_initial_state_check=self.parallel):
                if progress_every and sampler.iteration % progress_every == 0:
                    now = time.time()
                    per_step = (now - last_time) / max(sampler.iteration - last_step, 1)
                    self.print(f"Step {sampler.iteration} out of {total} "
                               f"({1e3 * per_step:.0f} ms/step over the last {sampler.iteration - last_step})")
                    last_time, last_step = now, sampler.iteration
                if convergence and self._converged(sampler, convergence):
                    break
        finally:
            if storage is not None:
                storage.flush()
                self.print(f"chain written to {storage.filename}: {storage.iteration} steps")
            if previous_handler is not None:
                signal.signal(signal.SIGTERM, previous_handler)
            if single:
                self.comm.bcast(("stop", None), root=0)
                self._report_mpi_work(
                    self.comm.gather((processor_name(), self._n_evaluated), root=0)
                )

        return self._finish_chain(sampler, convergence, zmask=zmask, single=single)

    # ------------------------------------------------------------ backends

    def set_numerical_backend(self, name):
        """Select the array backend of the minimizer and sampler evaluations.

        ``"numpy"`` (default): the native likelihood. ``"jax"``: the compiled
        DR1+hires baseline likelihood of :mod:`cup1d.numerics` (setup checks
        the configuration with ``validate_jax_baseline``): exact residual
        Jacobians for least squares and Gauss-Newton errors
        (:attr:`compiled_residuals`), and a compiled batch posterior with
        blobs for emcee (same values and floor as
        :meth:`log_prob_and_blobs_batch`). A redshift mask always uses NumPy.
        """
        name = str(name).lower()
        if name not in ("numpy", "jax", "auto"):
            raise ValueError(f"numerical_backend must be 'numpy', 'jax' or 'auto', not {name!r}")
        if name == "auto":
            # JAX for the configurations it supports, NumPy otherwise
            try:
                self.set_numerical_backend("jax")
                self.print("numerical_backend auto: jax")
            except (ImportError, RuntimeError, ValueError) as error:
                self.print(f"numerical_backend auto: numpy ({error})")
                self.set_numerical_backend("numpy")
            return
        self.numerical_backend = name
        self.compiled_residuals = None
        self._jax_batch_posterior = None
        if name == "numpy":
            return
        from cup1d.numerics.backend import validate_jax_baseline
        from cup1d.numerics.minimize import CompiledResiduals

        args = getattr(self.like, "args", None)
        if args is not None:
            validate_jax_baseline(args)
        self.compiled_residuals = CompiledResiduals(self.like)
        if getattr(self.like, "marg_names", None) and getattr(self.like, "truth", None) is not None:
            self.set_truth()

    def _gpu_walkers(self):
        """``mcmc.n_walkers_gpu`` when the JAX backend runs on a GPU, else 0."""
        if getattr(self, "numerical_backend", "numpy") != "jax":
            return 0
        import jax

        if jax.devices()[0].platform != "gpu":
            return 0
        value = inference_setting(getattr(self.like, "args", None), "mcmc", "n_walkers_gpu")
        return int(value or 0)

    def numerics_metadata(self):
        """Backend, precision, device, versions and seeds recorded with results."""
        import platform

        meta = {"numerical_backend": getattr(self, "numerical_backend", "numpy"),
                "dtype": "float64", "python": platform.python_version(),
                "numpy": np.__version__, "sampler": getattr(self, "sampler_name", None)}
        args = getattr(self.like, "args", None)
        if args is not None and hasattr(args, "config_fingerprint"):
            meta["config_fingerprint"] = args.config_fingerprint()
        if meta["numerical_backend"] == "jax":
            import jax

            meta["jax"] = jax.__version__
            meta["device"] = str(jax.devices()[0])
            meta["jax_enable_x64"] = bool(jax.config.read("jax_enable_x64"))
        if meta["sampler"] == "nuts":
            import numpyro

            meta["numpyro"] = numpyro.__version__
            meta["nuts_settings"] = copy.deepcopy(getattr(self, "nuts_settings", None))
        return meta

    def _jax_log_prob_batch(self, values):
        """Compiled batch log posterior (emcee with the JAX backend; no blobs)."""
        import jax.numpy as jnp

        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.ndim:
            raise ValueError(f"expected sampling points with shape (n, {self.ndim}); got {values.shape}")
        out = self.compiled_residuals.evaluate_batch(jnp.asarray(values))
        return np.asarray(out["legacy_log_posterior"], dtype=float)

    def _jax_log_prob_and_blobs_batch(self, values):
        """Compiled :meth:`log_prob_and_blobs_batch` (emcee with the JAX backend)."""
        import jax.numpy as jnp

        values = np.asarray(values, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.ndim:
            raise ValueError(f"expected sampling points with shape (n, {self.ndim}); got {values.shape}")
        compiled = self.compiled_residuals
        out = compiled.evaluate_batch(jnp.asarray(values))
        log_post = np.asarray(out["legacy_log_posterior"], dtype=float)
        blobs = np.stack([np.asarray(out["legacy_blob"][name], dtype=float)
                          for name in self.blob_names], axis=1)
        return [(log_post[i], *blobs[i]) for i in range(len(values))]

    def run_nuts(self, pini=None, settings=None):
        """NumPyro NUTS on the unit cube (``sampler: nuts``; JAX backend).

        Chains start at dispersed admissible points drawn as the emcee walkers
        (:meth:`get_initial_walkers`, Gaussian with the covariance of the best fit
        around ``pini``), which also initializes the dense mass matrix. The
        stored arrays keep the existing layout with explicit axes:
        ``chain`` ``(draw, chain, ndim)``, ``lnprob`` (ordinary cup1d log
        posterior) and ``blobs`` ``(draw, chain, n_blob)``; warmup draws are not
        stored (``nburn = 0``, ``thin = 1``). NUTS diagnostics (R-hat, ESS,
        divergences, tree depth, E-BFMI) are in :attr:`sampler_diagnostics`,
        the per-draw sampler fields in :attr:`nuts_fields`.

        Parameters
        ----------
        pini : array-like, optional
            Unit-cube centre of the starts; default :attr:`mle_cube`.
        settings : dict, optional
            Overrides of the ``nuts`` section of the configuration.
        """
        from cup1d.inference.numpyro_sampler import LikelihoodNuts, NutsSettings, gates, summarize

        if getattr(self, "numerical_backend", "numpy") != "jax":
            raise ValueError("sampler: nuts needs numerical_backend: jax")
        args = getattr(self.like, "args", None)
        config = {key: inference_setting(args, "nuts", key)
                  for key in ("num_warmup", "num_samples", "num_chains", "seed", "target_accept_prob",
                              "max_tree_depth", "dense_mass", "chain_method")}
        config.update(settings or {})
        config["seed"] = 0 if config["seed"] is None else int(config["seed"])
        self.nuts_settings = dict(config)
        nuts_settings = NutsSettings(**config)
        if pini is None:
            pini = self.mle_cube
        pini = np.asarray(pini, dtype=float)

        # dispersed admissible starts, drawn as the emcee walkers (own seed)
        covariance = getattr(self, "mle_covariance_cube", None)
        if covariance is None:
            from cup1d.numerics.minimize import gauss_newton_hessian

            curvature = gauss_newton_hessian(self, self.compiled_residuals, cube=pini)
            covariance = np.linalg.inv(curvature + 12.0 * np.eye(self.ndim))
            self.mle_covariance_cube = covariance
        nwalkers, rng = self.nwalkers, self.rng
        try:
            self.nwalkers = nuts_settings.num_chains
            self.rng = np.random.default_rng(np.random.SeedSequence(config["seed"], spawn_key=(1,)))
            starts = self.get_initial_walkers(pini=pini)
        finally:
            self.nwalkers, self.rng = nwalkers, rng

        nuts = LikelihoodNuts(self.like)
        self.print(f"Running NUTS: {nuts_settings.num_chains} chains, {nuts_settings.num_warmup} warmup "
                   f"and {nuts_settings.num_samples} draws each ({nuts_settings.chain_method})")
        result = nuts.run(starts, nuts_settings, log=self.print, cube_covariance=covariance)
        self.sampler_name = "nuts"
        self.nburn, self.thin = 0, 1
        self.chain = np.swapaxes(result["cube"], 0, 1)
        self.lnprob = np.swapaxes(result["log_posterior"], 0, 1)
        blobs = np.stack([result["blobs"][name] for name in self.blob_names], axis=-1)
        self.blobs = np.swapaxes(blobs, 0, 1)
        self.derived = None  # star parameters only (saved from the blobs)
        summary = summarize(result["cube"], list(self.like.free_params), result)
        summary["gates"] = {key: bool(value) for key, value in gates(summary).items()}
        summary["chain_axes"] = ("draw", "chain", "parameter")
        summary["support_fraction"] = float(np.mean(result["support"]))
        self.sampler_diagnostics = summary
        self.nuts_fields = {key: result[key] for key in
                            ("potential_energy", "diverging", "num_steps", "tree_depth",
                             "accept_prob", "energy", "step_size", "inverse_mass_matrix",
                             "init_cube")}
        self.print("NUTS diagnostics: max rank R-hat {:.4f}, min bulk ESS {:.0f}, min tail ESS {:.0f}, "
                   "{} divergences, {} saturated trees, {:.0f} s".format(
                       summary["max_rhat"], summary["min_ess_bulk"], summary["min_ess_tail"],
                       summary["divergences"], summary["tree_depth_saturated"], summary["seconds"]))
        failed = [key for key, value in summary["gates"].items() if not value]
        if failed:
            warn_once("NUTS validation gates not met: " + "; ".join(failed), key="nuts-gates")
        map_ind = np.argmax(self.lnprob.reshape(-1))
        map_chain = self.chain.reshape(-1, self.ndim)[map_ind]
        self.set_mle(map_chain, self.get_chi2(map_chain))
        self.blobs = blinding.apply_blinding(self.like.blind, self.blobs)
        return result

    def _finish_chain(self, sampler, convergence, zmask=None, burn_in=None, single=False):
        """Burn-in, thinning, stored chain, derived quantities, diagnostics and MAP.

        ``burn_in`` (steps) replaces the adaptive or configured burn-in;
        ``single``: one ensemble evaluated by all MPI ranks (no gather).

        Adaptive burn-in (decided once, here; decision 2026-12-18): ``burn_in_min_tau`` (3) times
        the largest autocorrelation time, first of the second half of the chain, then of the chain
        kept after that burn-in, raised until it holds for the latter (capped at half the chain),
        and at least ``n_burn_in``. The log-posterior rule used before cut long chains far too late
        on single chunk fluctuations (DR1 lace_mpg chain_2: 38000 steps, against 3 tau ~ 5000). The stored chain keeps about
        ``stored_steps_per_walker`` steps per walker.
        """
        n_steps = sampler.iteration
        fine = max(1, self.thin // 4)

        def autocorr(discard):
            if n_steps - discard < 2 * fine:
                return None
            return np.asarray(sampler.get_autocorr_time(discard=discard, thin=fine, tol=0), dtype=float)

        if burn_in is not None:
            self.nburn = int(burn_in)
        elif convergence is not None and convergence["adaptive"]:
            tau_half = autocorr(n_steps // 2)
            floor = 0
            if tau_half is not None and np.isfinite(tau_half).any():
                floor = min(int(np.ceil(float(convergence.get("min_tau", 0) or 0) * np.nanmax(tau_half))),
                            n_steps // 2)
            burn = max(floor, self.nburn)
            # the floor must hold for the tau of the chain that is kept (reported in the
            # diagnostics), not only for that of the second half: raise it until it does
            min_tau = float(convergence.get("min_tau", 0) or 0)
            for _ in range(10):
                tau_kept = autocorr(burn) if min_tau else None
                if tau_kept is None or not np.isfinite(tau_kept).any():
                    break
                need = min(int(np.ceil(min_tau * np.nanmax(tau_kept))), n_steps // 2)
                if need <= burn:
                    break
                floor = burn = need
            if burn >= n_steps // 2:
                warn_once(f"burn-in capped at half the chain ({burn} steps): fewer than "
                          f"{2 * min_tau:g} tau in total; run it longer", key="burn-in-capped")
            self.print(f"burn-in {burn} steps: {min_tau:g} x tau {floor}, minimum {self.nburn}")
            self.nburn = burn
        tau = autocorr(self.nburn)
        if convergence is not None and convergence["adaptive_thin"] and n_steps > self.nburn:
            keep = int(convergence.get("stored_steps_per_walker", 0) or 0)
            thin = max(1, (n_steps - self.nburn) // keep) if keep else self.thin
            self.print(f"thinning the stored chain by {thin}: {(n_steps - self.nburn) // thin} steps per "
                       f"walker (mcmc.stored_steps_per_walker {keep})")
            self.thin = thin
        _lnprob = sampler.get_log_prob(flat=False, discard=self.nburn, thin=self.thin)
        _chain = sampler.get_chain(flat=False, discard=self.nburn, thin=self.thin)
        _acceptance = np.asarray(sampler.acceptance_fraction)
        if self.parallel and not single and self.size > 1:
            gathered = self.comm.gather((_lnprob, _chain, _acceptance), root=0)
            if self.rank != 0:
                return sampler
            self.lnprob = np.concatenate([g[0] for g in gathered], axis=1)
            self.chain = np.concatenate([g[1] for g in gathered], axis=1)
            acceptance = np.concatenate([g[2] for g in gathered])
            ensembles = self.size
        else:
            self.lnprob, self.chain = _lnprob, _chain
            acceptance, ensembles = _acceptance, 1
        self.sampler_name = "emcee"

        self.sampler_diagnostics = sampler_diagnostics(
            self.chain, acceptance, ensembles=ensembles,
            names=list(self.like.free_params), thin=self.thin, burn_in=self.nburn,
        )
        if tau is not None:
            # the stored chain is thinned: report the estimate of the full chain
            self.sampler_diagnostics["tau"] = tau
            self.sampler_diagnostics["steps_over_tau"] = float(
                self.sampler_diagnostics["n_steps"] / np.nanmax(tau))
        theory = self.like.theory
        checks = getattr(theory, "hull_checks", 0)
        # NumPy evaluations only: with the JAX backend they are the initial walker draws
        if checks and getattr(self, "numerical_backend", "numpy") == "numpy":
            # rank 0's evaluations: a representative fraction
            self.sampler_diagnostics["hull_rejected_fraction"] = theory.hull_rejections / checks
        self.print(format_sampler_diagnostics(self.sampler_diagnostics))
        map_ind = np.argmax(self.lnprob.reshape(-1))
        map_chain = self.chain.reshape(-1, self.chain.shape[-1])[map_ind]
        # lnprob includes the log prior; compare on the likelihood chi2
        # used by the minimizer, and keep the minimizer MLE (and its
        # error estimates) unless the chain found a better point.
        map_chi2 = self.get_chi2(map_chain, zmask=zmask)
        self.set_mle(map_chain, map_chi2)
        self.set_derived()
        return sampler

    def set_derived(self):
        """Derived quantities of the stored chain (:mod:`cup1d.inference.derived`).

        Sets :attr:`derived` (saved as ``derived.npz``) and :attr:`blobs`
        (star parameters, blinded, in the structured blob layout).
        """
        from cup1d.inference.derived import derived_quantities, star_blobs

        start = time.time()
        self.derived = derived_quantities(self, self.chain, log=self.print)
        self.blobs = star_blobs(self.derived)
        self.print(f"derived quantities in {time.time() - start:.1f} s")

    def reload_chain(self, burn_in=None):
        """Stored chain again from ``emcee_chain.h5``, with another burn-in.

        Parameters
        ----------
        burn_in : int or None
            Steps to discard; ``None`` applies the adaptive burn-in
            (``burn_in_min_tau`` x tau) to the stored chain.

        Re-derives the thinning, the stored ``chain`` / ``lnprob`` / ``blobs``,
        the diagnostics and the MAP exactly as at the end of
        :meth:`run_sampler` (one process; save with
        :meth:`save_sampler_results`).
        """
        import emcee

        path = Path(self.save_directory) / "emcee_chain.h5"
        if not path.is_file():
            raise FileNotFoundError(f"no stored chain {path}")
        from cup1d.inference.emcee_backend import BufferedHDFBackend

        # read once into memory: tau, burn-in and thinning then use the memory copy
        storage = BufferedHDFBackend(str(path), read_only=True)
        sampler = emcee.EnsembleSampler(storage.shape[0], storage.shape[1], lambda x: 0.0,
                                        backend=storage)
        self.nwalkers = storage.shape[0]
        # configured thinning (the restored one is the adaptive thinning of the
        # previous extraction, too coarse to estimate tau again)
        args = getattr(self.like, "args", None)
        self.thin = int((getattr(args, "mcmc", None) or {}).get("thin", 20) or 1)
        parallel, self.parallel = self.parallel, False
        try:
            convergence = self._convergence_settings(single=False)
            if burn_in is None and (convergence is None or not convergence["adaptive"]):
                convergence = dict(convergence or {}, adaptive=True, adaptive_thin=True,
                                   min_tau=float(inference_setting(self.like.args, "mcmc", "burn_in_min_tau") or 0))
            self.print(f"stored chain {path}: {storage.iteration} steps, {self.nwalkers} walkers")
            return self._finish_chain(sampler, convergence, burn_in=burn_in, single=True)
        finally:
            self.parallel = parallel

    def _convergence_settings(self, single):
        """Early-stopping settings (``mcmc.converged_steps_over_tau`` ...), or None."""
        args = getattr(self.like, "args", None)
        target = inference_setting(args, "mcmc", "converged_steps_over_tau")
        adaptive = bool(inference_setting(args, "mcmc", "adaptive_burn_in"))
        if not target and not adaptive:
            return None
        if self.parallel and self.size > 1 and not single:
            # independent ensembles would stop (and discard) at different steps
            self.print("no early stop or adaptive burn-in with independent ensembles: "
                       "running every step, fixed burn-in")
            return None
        return {
            "target": float(target) if target else None,
            "adaptive": adaptive,
            "every": int(inference_setting(args, "mcmc", "convergence_check_every")),
            "rtol": float(inference_setting(args, "mcmc", "convergence_tau_rtol")),
            "first_check": int(inference_setting(args, "mcmc", "convergence_first_check")),
            "adaptive_thin": bool(inference_setting(args, "mcmc", "adaptive_thin")),
            "stored_steps_per_walker": int(inference_setting(args, "mcmc", "stored_steps_per_walker") or 0),
            "min_tau": float(inference_setting(args, "mcmc", "burn_in_min_tau") or 0),
            "previous": None,
        }

    def _converged(self, sampler, settings):
        """Whether the chain reaches the convergence criterion.

        Every ``every`` steps the integrated autocorrelation time tau of each
        parameter is estimated, thinned by :attr:`thin`, on the chain kept
        after a burn-in of ``min_tau`` times the largest tau of the second half
        (at least :attr:`nburn`, at most half the chain), the rule of the final
        adaptive burn-in. The chain is converged when the kept steps exceed
        ``target`` times the largest tau of the kept chain (the quantity the
        final diagnostics report) and no tau changed by more than ``rtol``
        since the previous check. (Until 2026-12-20: steps and tau of the
        second half, which ran chains to ~2x the target.)
        """
        if (settings["target"] is None or sampler.iteration < settings["first_check"]
                or sampler.iteration % settings["every"]):
            return False
        half = max(self.nburn, sampler.iteration // 2)
        if sampler.iteration - half < 2 * self.thin:
            return False
        tau = np.asarray(sampler.get_autocorr_time(discard=half, thin=self.thin, tol=0))
        if np.isfinite(tau).any():
            discard = int(min(half, max(self.nburn, np.ceil(settings.get("min_tau", 0) * np.nanmax(tau)))))
            if discard < half:
                tau = np.asarray(sampler.get_autocorr_time(discard=discard, thin=self.thin, tol=0))
        else:
            discard = half
        production = sampler.iteration - discard
        if not np.isfinite(tau).any():
            self.print(f"step {sampler.iteration}: autocorrelation time not finite, check skipped")
            settings["previous"] = None
            return False
        previous, settings["previous"] = settings["previous"], tau
        worst = int(np.nanargmax(tau))
        ratio = production / tau[worst]
        change = (np.nanmax(np.abs(tau - previous) / tau) if previous is not None else np.inf)
        converged = ratio > settings["target"] and change < settings["rtol"]
        self.print(
            f"step {sampler.iteration}: largest autocorrelation time {tau[worst]:.0f} steps "
            f"({list(self.like.free_params)[worst]}, kept chain after {discard} burn-in), steps/tau = {ratio:.1f} "
            f"(target {settings['target']:.0f}), largest change of tau "
            + (f"{100 * change:.1f}%" if np.isfinite(change) else "n/a")
            + (" -> converged, stopping" if converged else "")
        )
        return converged

    def _rows_of_rank(self, n_rows, rank):
        """Walkers evaluated by ``rank`` (round robin, balanced)."""
        return np.arange(rank, n_rows, self.size)

    def _report_mpi_work(self, gathered):
        """Print how the walker evaluations were shared over ranks and nodes.

        ``gathered`` holds ``(node name, evaluations)`` of every rank. A rank
        with no evaluations (while there were at least as many walkers as
        ranks) means it never took part in the sampling.
        """
        nodes = sorted({node for node, _ in gathered})
        counts = np.array([count for _, count in gathered])
        idle = np.flatnonzero(counts == 0)
        self.print(
            f"MPI check: {len(gathered)} ranks on {len(nodes)} node(s) "
            f"({', '.join(nodes[:4])}{', ...' if len(nodes) > 4 else ''}); "
            f"walker evaluations per rank: min {counts.min()}, max {counts.max()}, "
            f"total {counts.sum()}"
            + (f"; IDLE ranks: {idle.tolist()}" if len(idle) else "; every rank worked")
        )

    def _evaluate_rows(self, local_func, vectorized, coords, rank):
        """Evaluate this rank's share of a batch: ``(indices, results)``."""
        rows = self._rows_of_rank(len(coords), rank)
        self._n_evaluated = getattr(self, "_n_evaluated", 0) + len(rows)
        if len(rows) == 0:
            return rows, []
        if vectorized:
            results = list(local_func(coords[rows]))
        else:
            results = [local_func(coords[row]) for row in rows]
        return rows, results

    def _distributed_log_prob(self, local_func, vectorized):
        """Vectorized emcee callable on rank 0 that shares walkers over ranks."""

        def log_prob(coords):
            coords = np.asarray(coords)
            self.comm.bcast(("evaluate", coords), root=0)
            own = self._evaluate_rows(local_func, vectorized, coords, 0)
            gathered = self.comm.gather(own, root=0)
            results = [None] * len(coords)
            for rows, values in gathered:
                for row, value in zip(rows, values):
                    results[row] = value
            return results

        return log_prob

    def _serve_walkers(self, local_func, vectorized):
        """Worker ranks: evaluate the walkers broadcast by rank 0 until told to stop."""
        while True:
            command, coords = self.comm.bcast(None, root=0)
            if command == "stop":
                return
            self.comm.gather(self._evaluate_rows(local_func, vectorized, coords, self.rank), root=0)

    def _masked_coordinates(self, x_base, mask_pars):
        """Return the varied coordinates and an expander for masked minimizers.

        With ``mask_pars`` the objective replaces the fixed coordinates, so a
        minimizer over the full cube would drift along them and return a point
        whose "fixed" coordinates moved. Minimizing over the free coordinates
        only avoids that and lowers the dimension.

        Parameters
        ----------
        x_base : array-like
            Unit-cube point supplying the fixed coordinates.
        mask_pars : bool
            Hold the likelihood parameters marked fixed at ``x_base``.

        Returns
        -------
        ind_free : ndarray
            Indices of the minimized coordinates.
        expand : callable
            Maps a vector of the minimized coordinates to a full unit-cube point.
        """
        x_base = np.asarray(x_base, dtype=float).copy()
        ind_free = np.arange(len(x_base))
        if mask_pars:
            ind_free = np.array([ii for ii, parameter in enumerate(self.like.free_params.values())
                                 if not parameter["fixed"]], dtype=int)

        def expand(x_free):
            x = x_base.copy()
            x[ind_free] = x_free
            return x

        return ind_free, expand

    def _igm_fiducial_cube(self, cube):
        """``cube`` with every free IGM coefficient at its fiducial value (the model's ``fid_vals``).

        The fiducial IGM histories are those of the reference simulation (mpg_central), a training
        point, so with them the emulator inputs usually lie inside the training hull even when the
        prior centre does not (e.g. kF and kF_filt with few redshift nodes). Returns None if a
        fiducial value cannot be placed in the cube.
        """
        out = np.asarray(cube, dtype=float).copy()
        names = list(self.like.free_param_names)
        for model in self.like.theory.model_igm.models.values():
            for name in model.get_parameters():
                if name not in names:
                    continue
                family, index = name.rsplit("_", 1)
                fid = np.atleast_1d(np.asarray(model.fid_vals.get(family, []), dtype=float))
                if fid.size == 0:
                    return None
                value = fid[int(index)] if fid.size > int(index) else fid[-1]
                try:
                    out[names.index(name)] = np.clip(self.value_in_cube(name, value), 0.0, 1.0)
                except Exception:
                    return None
        return out

    def admissible_start(self, cube, zmask=None, n_bisect=None):
        """Closest point to ``cube`` accepted by the star priors and the training hull.

        Bisects along the segment from ``cube`` to the same point with the
        IGM coordinates at the centre of their priors (then at their fiducial
        histories, then to the centre of the whole cube, if rejected too).

        Parameters
        ----------
        cube : ndarray
            Rejected unit-cube point.
        zmask : float, optional
            Diagnostic redshift (as :meth:`get_chi2`).
        n_bisect : int, optional
            Bisection steps (precision ``2**-n_bisect`` along the segment);
            default ``minimizer.n_bisect`` of the configuration (20).

        Returns
        -------
        ndarray
            Accepted point, as close to ``cube`` as the bisection resolves.

        Raises
        ------
        ValueError
            If neither target point is accepted.
        """
        if n_bisect is None:
            n_bisect = int(inference_setting(getattr(getattr(self, "like", None), "args", None), "minimizer", "n_bisect"))
        cube = np.asarray(cube, dtype=float)
        igm_names = {name for model in self.like.theory.model_igm.models.values()
                     for name in model.get_parameters()}
        igm = np.array([name in igm_names for name in self.like.free_param_names])
        target = cube.copy()
        target[igm] = 0.5
        for candidate in (target, self._igm_fiducial_cube(cube), np.full_like(cube, 0.5)):
            if candidate is not None and np.isfinite(self.get_chi2(candidate, zmask=zmask)):
                break
        else:
            raise ValueError("no admissible starting point: the IGM prior centre, the fiducial IGM "
                             "histories and the cube centre are all rejected (star priors or training hull)")
        low, high = 0.0, 1.0  # rejected at low, accepted at high
        for _ in range(n_bisect):
            middle = 0.5 * (low + high)
            if np.isfinite(self.get_chi2(cube + middle * (candidate - cube), zmask=zmask)):
                high = middle
            else:
                low = middle
        start = cube + high * (candidate - cube)
        self.print(
            f"The starting point is rejected (star priors or training hull); starting at the "
            f"closest accepted point, {high:.4f} of the way to the IGM prior centre"
        )
        return start

    @_limited_threads(default=1)
    def run_minimizer(
        self,
        log_func_minimize=None,
        p0=None,
        burn_in=False,
        zmask=None,
        mask_pars=False,
        restart=False,
        neval=None,
        chi2_tol=None,
        estimate_errors=False,
        hessian_step=None,
        error_method=None,
    ):
        """Minimize the negative log posterior: least squares, then a Nelder--Mead check.

        ``minimizer.method`` ``least_squares`` (default): trust-region least squares on the
        whitened residuals (:meth:`Likelihood.whitened_residuals`; points outside the
        training hull are a wall), then, with ``minimizer.check_nelder_mead``, bounded
        Nelder--Mead restarts from its minimum, keeping the lower posterior.
        ``nelder_mead``, or with a redshift mask, a custom objective or analytic
        marginalization: Nelder--Mead only. ``lbfgsb`` (JAX backend only): bounded
        L-BFGS-B on the same whitened cost with exact reverse-mode gradients
        (``minimizer.lbfgsb_maxiter``), then the same Nelder--Mead check.

        Parameters
        ----------
        log_func_minimize : callable, optional
            Negative-log-posterior callable in unit-cube coordinates (default
            :meth:`minus_log_prob`). Least squares (``minimizer.method``) needs the default.
        p0 : mapping or array-like, optional
            Named physical values or initial unit-cube point.  Defaults to the
            centre of the unit cube.
        burn_in : bool, default=False
            Perform Latin-hypercube-started preliminary local searches before
            the main minimization.
        zmask : array-like, optional
            Redshift mask passed to the objective.
        mask_pars : bool, default=False
            Keep likelihood parameters marked ``fixed`` at their initial
            unit-cube values during minimization.
        restart : bool, default=False
            Reset stored-MLE comparison state before running.
        neval : int, optional
            Maximum function evaluations and iterations per SciPy search;
            default ``minimizer.neval`` of the configuration (1000).
        chi2_tol : float, optional
            Absolute objective tolerance used by Nelder--Mead and repeat
            stopping logic; default ``minimizer.chi2_tol`` (0.1). The other
            settings, ``minimizer.xatol`` (1e-6) and
            ``minimizer.max_restarts`` (null: no limit), come from the
            configuration only.
        estimate_errors : bool, default=False
            Estimate local MLE errors after a fit.
        hessian_step : float, optional
            Displacement passed to MLE-error estimation (``errors.step``).
        error_method : str, optional
            Curvature estimator passed to :meth:`estimate_mle_errors`
            (``errors.method``).

        Notes
        -----
        The fitted unit-cube point and chi-squared are passed to
        :meth:`set_mle`; this method returns ``None``.
        """

        def set_log_func_minimize(pini, zmask=None, mask_pars=False):
            """Prepare an objective with optional redshift and fixed-coordinate masks.

            Parameters
            ----------
            pini : array-like
                Initial unit-cube point supplying fixed-coordinate values.
            zmask : array-like, optional
                Redshift mask forwarded to ``log_func_minimize``.
            mask_pars : bool, default=False
                Replace likelihood parameters marked fixed before each call.

            Returns
            -------
            callable
                Objective accepting a complete unit-cube parameter vector.
            """
            if mask_pars == False:
                if zmask is not None:
                    fun = lambda x: log_func_minimize(x, zmask=zmask)
                    return fun
                else:
                    return log_func_minimize
            else:
                ind_fix = []
                for ii, parameter in enumerate(self.like.free_params.values()):
                    if parameter["fixed"]:
                        ind_fix.append(ii)
                ind_fix = np.array(ind_fix, dtype=int)  # int even when nothing is fixed
                pfix = pini[ind_fix]
                if zmask is not None:
                    fun = lambda x: log_func_minimize(
                        x, zmask=zmask, ind_fix=ind_fix, pfix=pfix
                    )
                    return fun
                else:
                    fun = lambda x: log_func_minimize(x, ind_fix=ind_fix, pfix=pfix)
                    return fun

        if log_func_minimize is None:
            log_func_minimize = self.minus_log_prob
        args = getattr(getattr(self, "like", None), "args", None)
        if neval is None:
            neval = int(inference_setting(args, "minimizer", "neval"))
        if chi2_tol is None:
            chi2_tol = float(inference_setting(args, "minimizer", "chi2_tol"))
        xatol = float(inference_setting(args, "minimizer", "xatol"))
        max_restarts = inference_setting(args, "minimizer", "max_restarts")

        if isinstance(p0, Mapping):
            p0 = self.sampling_point_from_parameters(p0)
        _log_func_minimize = set_log_func_minimize(p0, zmask=zmask, mask_pars=mask_pars)
        compiled = getattr(self, "compiled_residuals", None)
        if compiled is not None and zmask is None and log_func_minimize == self.minus_log_prob:
            # JAX backend: the same floored -log posterior, compiled
            fixed = ([ii for ii, parameter in enumerate(self.like.free_params.values()) if parameter["fixed"]]
                     if mask_pars else [])
            fixed_values = None if p0 is None or not fixed else np.asarray(p0)[fixed]

            def _log_func_minimize(values):
                values = np.asarray(values, dtype=float).copy()
                if fixed and fixed_values is not None:
                    values[fixed] = fixed_values
                return -compiled.log_posterior(values)[0]

        if restart:
            self.mle_chi2 = 1e10

        npars = len(self.like.free_params)

        if p0 is not None:
            # start at the initial value
            mle_cube = p0.copy()
        else:
            # star at the center of the parameter space
            mle_cube = np.ones(npars) * 0.5

        ind_free, expand = self._masked_coordinates(mle_cube, mask_pars)

        def nelder_mead(pini):
            """Nelder-Mead over the minimized coordinates, returning full points."""
            res = minimize(
                lambda x_free: _log_func_minimize(expand(x_free)),
                pini[ind_free],
                method="Nelder-Mead",
                bounds=((0.0, 1.0),) * len(ind_free),
                options={
                    "fatol": 0.5 * chi2_tol,  # on -log P: chi2_tol in -2 log P
                    "xatol": xatol,  # needed to reach the good convergence
                    "maxiter": neval,
                    "maxfev": neval,
                },
            )
            res.x = expand(res.x)
            return res

        if burn_in:

            from scipy.stats import qmc

            # random starting points
            _chi2 = 1e10
            nsamples = 25
            sig = 0.25
            niter = 1

            lhs_sampler = qmc.LatinHypercube(d=npars, seed=42)
            arr_p0 = lhs_sampler.random(n=nsamples)

            # star minimization at different points, keep best
            # we hope it is easier to get to the local minima
            for it in range(niter):
                if it == 0:
                    pnext0 = mle_cube.copy()
                self.print("it, pnext0", it, pnext0[:2])
                for ii in range(nsamples):
                    pini = pnext0 + (arr_p0[ii, :] - 0.5) * sig / (ii + 1)
                    pini[pini <= 0] = 0.05
                    pini[pini >= 1] = 0.95

                    res = nelder_mead(pini)
                    self.print("ITER", it, ii, res.fun, pini[:2], res.x[:2])
                    if res.fun < _chi2:
                        _chi2 = res.fun
                        pnext = res.x
                pnext0 = pnext.copy()
            mle_cube = pnext0

        chi2_ini = self.get_chi2(mle_cube, zmask=zmask)
        if not np.isfinite(chi2_ini):
            # rejected start (star priors or training hull): the posterior is
            # flat there and Nelder-Mead cannot move
            mle_cube = self.admissible_start(mle_cube, zmask=zmask)
            chi2_ini = self.get_chi2(mle_cube, zmask=zmask)
        method = inference_setting(args, "minimizer", "method")
        # least squares needs the plain Gaussian posterior of the default objective (no redshift
        # mask, no analytic marginalization); otherwise Nelder-Mead
        marginalized = bool(getattr(self.like, "marg_names", None))
        plain = (zmask is None and log_func_minimize == self.minus_log_prob and not marginalized)
        if method not in ("least_squares", "lbfgsb", "nelder_mead"):
            raise ValueError(f"minimizer.method {method!r}: least_squares, lbfgsb or nelder_mead")
        if method == "lbfgsb" and getattr(self, "compiled_residuals", None) is None:
            raise ValueError("minimizer.method lbfgsb needs numerical_backend: jax (exact gradients)")
        use_lbfgsb = method == "lbfgsb" and plain
        if (marginalized and zmask is None and log_func_minimize == self.minus_log_prob
                and getattr(self, "compiled_residuals", None) is not None and method != "nelder_mead"):
            # analytic marginalization: no least-squares form (ln det F); L-BFGS-B on -ln P_marg with the
            # exact JAX gradient (CompiledResiduals.cost_and_gradient), then the Nelder-Mead check
            use_lbfgsb = True
        use_lsq = method == "least_squares" and plain
        if use_lbfgsb:
            # bounded L-BFGS-B on 0.5 |r|^2 with the reverse-mode JAX gradient, then the
            # Nelder-Mead check (minimizer.check_nelder_mead), keeping the lower -ln posterior
            compiled = self.compiled_residuals
            base, index = mle_cube.copy(), np.asarray(ind_free)
            self.print(f"Starting L-BFGS-B minimization, chi2 = {chi2_ini:.4f}")
            result = lbfgsb_minimize(
                lambda x_free: compiled.cost_and_gradient(x_free, base=base, index=index),
                mle_cube[ind_free], compiled.n_residuals,
                maxiter=inference_setting(args, "minimizer", "lbfgsb_maxiter"), log=self.print)
            self.lbfgsb_result = result
            cube_new = expand(result.x)
            if np.isfinite(_log_func_minimize(cube_new)) and (
                    _log_func_minimize(cube_new) <= _log_func_minimize(mle_cube)):
                mle_cube = cube_new
            else:
                self.print("L-BFGS-B did not improve on the start: kept the start")
            self.print(f"L-BFGS-B: chi2 {chi2_ini:.4f} -> {self.get_chi2(mle_cube):.4f}")
        if use_lsq:
            # trust-region least squares on the whitened residuals (2026-12-10: lower chi2 than
            # Nelder-Mead on 57 of 60 mocks, ~1000-3000 calls), then a Nelder-Mead check from its
            # minimum (minimizer.check_nelder_mead), keeping the lower -ln posterior
            compiled = getattr(self, "compiled_residuals", None)
            jac = None
            if compiled is not None:
                # JAX backend: the same whitened residual with its automatic Jacobian
                base, index = mle_cube.copy(), np.asarray(ind_free)

                def residuals(x_free):
                    return compiled.residuals(x_free, base=base, index=index)

                def jac(x_free):
                    return compiled.jacobian(x_free, base=base, index=index)
            else:
                blocks = self.like.whitening_blocks()

                def residuals(x_free):
                    return self.like.whitened_residuals(self._values_from_input(expand(x_free)), blocks)

            r0 = residuals(mle_cube[ind_free])
            self.print(f"Starting least-squares minimization, chi2 = {chi2_ini:.4f}")
            lsq = least_squares_minimize(
                residuals, mle_cube[ind_free], len(r0),
                max_nfev=inference_setting(args, "minimizer", "lsq_max_nfev"),
                diff_step=float(inference_setting(args, "minimizer", "lsq_diff_step")), log=self.print,
                jac=jac)
            self.lsq_result = lsq
            cube_lsq = expand(lsq.x)
            if np.isfinite(_log_func_minimize(cube_lsq)) and (
                    _log_func_minimize(cube_lsq) <= _log_func_minimize(mle_cube)):
                mle_cube = cube_lsq
            else:
                self.print("least squares did not improve on the start: kept the start")
            self.print(f"least squares: chi2 {chi2_ini:.4f} -> {self.get_chi2(mle_cube):.4f}")
        derivative = use_lsq or use_lbfgsb
        if not derivative or inference_setting(args, "minimizer", "check_nelder_mead"):
            label = "Nelder-Mead check" if derivative else "Starting NM minimization"
            self.print(f"{label}, chi2 = {self.get_chi2(mle_cube, zmask=zmask):.4f}")
            # repeated Nelder-Mead runs from the best point (shared with lya_interface)
            result = nelder_mead_restarts(
                lambda x_free: _log_func_minimize(expand(x_free)),
                mle_cube[ind_free],
                neval=neval,
                chi2_tol=chi2_tol,
                xatol=xatol,
                max_restarts=max_restarts,
                log=self.print,
            )
            before = _log_func_minimize(mle_cube)
            if result.fun <= before:
                if derivative:
                    self.print(f"Nelder-Mead check: -2 ln P lower by {2 * (before - result.fun):.4f}")
                mle_cube = expand(result.x)
            self.print(result.message)
        chi2 = self.get_chi2(mle_cube, zmask=zmask)
        self.print(f"chi2 {chi2_ini:.4f} -> {chi2:.4f}")

        self.print("Passed out:", chi2)
        self.print(self.near_prior_bounds(mle_cube, fraction=0.05, text=True))
        self.print(self.training_hull_report(mle_cube))
        self.set_mle(mle_cube, chi2)
        if estimate_errors:
            self.estimate_mle_errors(
                hessian_step=hessian_step, zmask=zmask, method=error_method
            )

    def set_mle(self, mle_cube, mle_chi2, force=False):
        """Store a maximum-likelihood point and its derived cosmology.

        Parameters
        ----------
        mle_cube : array-like
            Best-fit unit-cube coordinates.
        mle_chi2 : float
            Chi-squared at ``mle_cube``.
        force : bool, default=False
            Replace stored fit state even when ``mle_chi2`` is not smaller
            than the current best value.

        Notes
        -----
        Replacing an MLE removes all persisted error-estimate attributes,
        rebuilds physical free parameters and compressed cosmology, and
        applies configured blinding only to the derived cosmology.
        """

        if hasattr(self, "mle_chi2") and not force:
            if mle_chi2 < self.mle_chi2:
                self.print("updating mle from ", self.mle_chi2, "to", mle_chi2)
                self.mle_chi2 = mle_chi2
            else:
                return
        else:
            self.mle_chi2 = mle_chi2

        # Error estimates belong to the previous MLE and must not survive a move.
        for name in self._PERSISTED_FIT_ATTRIBUTES:
            if hasattr(self, name):
                delattr(self, name)

        self.mle_cube = mle_cube
        like_pars = self.parameters_from_sampling_point(self.mle_cube)
        mle_no_cube = np.asarray(list(like_pars.values()))

        self.print("Fit params cube:", self.mle_cube)
        if not self.like.blind.is_blinded:
            # physical As, ns would reveal the blinded cosmology
            self.print("Fit params no cube:", mle_no_cube)

        star_pars = self.like.theory.get_star_params_for_parameters(like_pars)
        # true values; labelled as blinded once the offsets are added
        self.mle_cosmo = blinding.StarValues(
            {"Delta2_star": star_pars[0], "n_star": star_pars[1], "alpha_star": star_pars[2]}, blinded=False)
        self.mle_cosmo = blinding.apply_blinding(self.like.blind, self.mle_cosmo)

        self.lnprop_mle, *blobs = self.log_prob_and_blobs(self.mle_cube)

        # ``mle`` is the public full parameter point. Derived cosmological
        # quantities remain in ``mle_cosmo`` rather than mixing schemas.
        self.mle = parameter_space.point_from_values(self.like.free_params, like_pars)

        if "As" not in self.like.free_params:
            return

        self.print("Results are blinded" if self.like.blind.is_blinded else "Results are not blinded")

        for par in self.mle_cosmo:
            if par == "Delta2_star":
                if self.like.truth is not None:
                    self.print("MLE, Truth, MLE/Truth - 1")
                else:
                    self.print("MLE")

            val = np.round(self.mle_cosmo[par], 5)
            if self.like.truth is not None:
                if par in self.like.truth["like_params"]:
                    true = np.round(self.like.truth["like_params"][par], 5)
                    rat = np.round(
                        self.mle_cosmo[par] / self.like.truth["like_params"][par] - 1,
                        5,
                    )
                    self.print(par, val, true, rat)
            else:
                self.print(par, val)

    def _seed_sampler(self, sampler):
        """Seed an emcee sampler from this fitter's rank-local generator.

        Parameters
        ----------
        sampler : emcee.EnsembleSampler
            Sampler whose legacy ``random_state`` is set in place.

        Returns
        -------
        None
        """

        seed = int(self.rng.integers(0, np.iinfo(np.uint32).max))
        sampler.random_state = np.random.RandomState(seed).get_state()

    def get_initial_walkers(self, pini=None, rms=None, scale=None):
        """Initial unit-cube positions of all emcee walkers.

        Parameters
        ----------
        pini : array-like, optional
            Unit-cube centre.  Defaults to 0.5 for every parameter.
        rms : float, optional
            Width of the centred uniform ball used without a covariance;
            default ``mcmc.init_rms`` of the configuration (0.01).
        scale : float, optional
            Default ``mcmc.init_scale`` of the configuration (1).
            Walkers are drawn from a Gaussian with ``scale**2`` times the
            covariance of the best fit (``mle_covariance_cube``: exact JAX
            Hessian, Gauss--Newton only with NumPy; it includes
            the flat priors, so no direction is wider than the cube), as the
            lya_interface Cobaya chains, with the spread of every parameter
            capped at ``mcmc.init_max_sigma`` (0.05).

        Returns
        -------
        ndarray
            Shape ``(nwalkers, ndim)``, reflected into the unit cube.
        """

        args = getattr(getattr(self, "like", None), "args", None)
        if rms is None:
            rms = float(inference_setting(args, "mcmc", "init_rms"))
        if scale is None:
            scale = float(inference_setting(args, "mcmc", "init_scale"))
        centre = np.full(self.ndim, 0.5) if pini is None else np.asarray(pini, dtype=float)
        covariance = getattr(self, "mle_covariance_cube", None)
        if covariance is not None and pini is not None:
            covariance = np.asarray(covariance, dtype=float)
            max_sigma = inference_setting(args, "mcmc", "init_max_sigma")
            # symmetric square root: robust for a (nearly) singular matrix
            values, vectors = np.linalg.eigh(0.5 * (covariance + covariance.T))
            values = np.clip(values, 0.0, None)
            if max_sigma:
                # cap the wide principal axes of the ellipse at max_sigma (unit cube): where the
                # curvature vanishes (a null on the prior edge, a plateau) the walkers would
                # otherwise start over the whole prior. Capping the eigenvalues keeps a
                # sub-ellipse of the 1 sigma ellipse (narrow, degenerate directions untouched;
                # every marginal spread <= max_sigma). Capping each parameter's spread while
                # keeping the correlations did not: draws left the degeneracies and landed beyond
                # 1 sigma (2026-12-17: median Delta ln P 35.6 against 26.2 for 53 parameters).
                n_capped = int(np.sum(values > float(max_sigma) ** 2))
                if n_capped:
                    self.print(f"initial spread capped at {max_sigma} (unit cube) along {n_capped} of "
                               f"{len(values)} principal axes of the best-fit covariance")
                values = np.minimum(values, float(max_sigma) ** 2)
            root = vectors * np.sqrt(values)

            def offsets(n):
                return scale * self.rng.standard_normal((n, self.ndim)) @ root.T

            method = getattr(self, "mle_error_method", None) or "minimizer"
            self.print(f"set {self.nwalkers} walkers around the initial point "
                       f"({scale} x the {method} covariance of the best fit)")
        else:
            def offsets(n):
                return (self.rng.random((n, self.ndim)) - 0.5) * rms

            self.print(f"set {self.nwalkers} walkers in a ball of width {rms} around the initial point")

        def draw(n):
            # reflect at the cube edges (keeps distinct values: identical
            # values would freeze a coordinate under the stretch move)
            p = np.abs(centre + offsets(n))
            p = np.where(p > 1.0, 2.0 - p, p)
            return np.clip(p, 1e-9, 1 - 1e-9)

        p0 = draw(self.nwalkers)
        if pini is not None and getattr(self, "like", None) is not None:
            p0 = self._admissible_walkers(p0, centre, draw=draw)
        return p0

    def _admissible_walkers(self, p0, centre, draw=None, max_redraws=30, max_rounds=30, pool_factor=100,
                            max_pools=10, chunk=4096):
        """Replace walkers rejected by the posterior with accepted ones.

        Walkers drawn around a best fit near the edge of the training hull (or
        of the star priors) can start where the posterior is the floor
        ``min_log_like``, from which emcee's stretch move cannot recover.
        Walkers outside the region of probability ``mcmc.init_region_prob``
        (0.68) of the posterior about the best fit (chi2 with ndim degrees of
        freedom) are rejected as well.
        Rejected walkers are replaced by accepted draws from large pools of new
        candidates (``pool_factor`` times the number still missing, evaluated in
        batches of ``chunk``; up to ``max_pools`` pools), so the walkers follow the
        initial distribution truncated to the accepted region. Most draws can be
        rejected: around a DR1 best fit near the training hull, 90% of 1 sigma
        draws fall outside it (2026-12-17). Pulling walkers towards the best fit
        instead piles them up at the mode, where their posterior is far above the
        typical set of a high-dimensional posterior and the stretch move leaves
        them stuck for thousands of steps: only as a last resort (logged), walkers
        still rejected after the pools are pulled halfway towards ``centre`` (the
        best fit, which is accepted) per round.

        Parameters
        ----------
        p0 : ndarray, shape (nwalkers, ndim)
            Initial unit-cube positions.
        centre : ndarray, shape (ndim,)
            Accepted point.
        draw : callable, optional
            ``draw(n)`` returns ``n`` new initial positions; without it only
            the halving is done.
        max_redraws : int, default=30
            Unused (kept for compatibility); see ``max_pools``.
        max_rounds : int, default=30
            Halving rounds afterwards (``2**-30`` of the offset at most).
        pool_factor : int, default=100
            Candidates per missing walker in each pool.
        max_pools : int, default=10
            Pools of candidates before the halving.
        chunk : int, default=4096
            Candidates per batched posterior evaluation.

        Returns
        -------
        ndarray
            Positions with an accepted posterior (or the last round's).
        """
        p0 = np.array(p0, dtype=float)
        floor = self.like.min_log_like
        # walkers must also start inside the region of probability
        # mcmc.init_region_prob of the posterior about the best fit,
        # 2 (lnP_best - lnP) <= chi2_ndim quantile (0.68: the "1 sigma" region
        # in ndim dimensions, ~ndim + 0.5 sqrt(2 ndim)); robust to a noisy or
        # degenerate covariance. Not 2 Delta lnP <= 1: walkers
        # piled at the mode leave the stretch move stuck (see above).
        region = inference_setting(getattr(self.like, "args", None), "mcmc", "init_region_prob")
        if region:
            from scipy.stats import chi2 as chi2_dist

            best = float(self.log_prob_and_blobs_batch(np.asarray(centre)[None, :])[0][0])
            if np.isfinite(best) and best > floor:
                floor = max(floor, best - 0.5 * chi2_dist.ppf(float(region), self.ndim))
                self.print(f"initial walkers within the {region:.0%} region of the posterior: "
                           f"ln P > {floor:.1f} (best fit {best:.1f})")

        def accepted(points):
            log_post = np.concatenate([
                np.array([row[0] for row in self.log_prob_and_blobs_batch(points[i:i + chunk])], dtype=float)
                for i in range(0, len(points), chunk)])
            return log_post > floor

        rejected = np.flatnonzero(~accepted(p0))
        n_first = len(rejected)
        n_drawn = n_kept = 0
        for _ in range(max_pools if draw is not None else 0):
            if len(rejected) == 0:
                break
            pool = draw(min(pool_factor * len(rejected), 200_000))
            good = pool[accepted(pool)]
            n_drawn, n_kept = n_drawn + len(pool), n_kept + len(good)
            take = min(len(good), len(rejected))
            p0[rejected[:take]] = good[:take]
            rejected = rejected[take:]
        if n_first:
            self.print(f"replaced {n_first - len(rejected)} of {n_first} rejected initial walkers with "
                       f"accepted draws ({n_kept} of {n_drawn} candidates accepted, "
                       f"{n_kept / max(n_drawn, 1):.1%})")
        for round_ in range(max_rounds):
            if len(rejected) == 0:
                if round_:
                    self.print(f"LAST RESORT: {round_} halving rounds towards the best fit for the "
                               "walkers still rejected; they start compressed")
                return p0
            p0[rejected] = centre + 0.5 * (p0[rejected] - centre)
            rejected = rejected[~accepted(p0[rejected])]
        warn_once(f"{len(rejected)} initial walkers are still rejected by the "
                  "posterior after moving them towards the best fit", key="rejected-walkers")
        return p0

    def get_chain(self, cube=True, extra_nburn=0, delta_lnprob_cut=None, collapse=True):
        """Return retained sampler points, log posterior values, and blobs.

        Parameters
        ----------
        cube : bool, default=True
            Return unit-cube coordinates.  If false, convert coordinates to
            physical parameter values.
        extra_nburn : int, default=0
            Additional leading stored steps to discard.
        delta_lnprob_cut : float, optional
            Retain only samples within this log-posterior distance of the
            maximum after walker filtering.
        collapse : bool, default=True
            Flatten retained step and walker axes into a sample axis.

        Returns
        -------
        chain : ndarray
            Retained coordinates, with a trailing parameter axis.
        lnprob : ndarray
            Log posterior values aligned with ``chain``.
        blobs : ndarray
            Likelihood blobs aligned with ``chain``.

        Notes
        -----
        Unless ``explore`` is enabled, the method removes walkers rejected by
        :func:`cup1d.utils.utils.purge_chains` before other selection.
        """

        # mask walkers not converged
        if self.explore == False:
            mask, _ = purge_chains(self.lnprob[extra_nburn:, :])
        else:
            mask = np.ones(self.lnprob.shape[1], dtype=bool)

        # step, walker, param

        if collapse:
            lnprob = self.lnprob[extra_nburn:, mask].reshape(-1)
            chain = self.chain[extra_nburn:, mask, :].reshape(-1, self.chain.shape[-1])
            selected_blobs = self.blobs[extra_nburn:, mask]
            if selected_blobs.dtype.names is None:
                blobs = selected_blobs.reshape(-1, selected_blobs.shape[-1])
            else:
                blobs = selected_blobs.reshape(-1)
        else:
            lnprob = self.lnprob[extra_nburn:, mask]
            chain = self.chain[extra_nburn:, mask, :]
            blobs = self.blobs[extra_nburn:, mask]

        if delta_lnprob_cut:
            max_lnprob = np.max(lnprob)
            cut_lnprob = max_lnprob - delta_lnprob_cut
            mask = lnprob > cut_lnprob
            chain = chain[mask]
            lnprob = lnprob[mask]
            blobs = blobs[mask]

        if cube == False:
            cube_values = np.zeros_like(chain)
            for ip in range(chain.shape[-1]):
                name = self.like.free_param_names[ip]
                cube_values[..., ip] = self.value_from_cube(name, chain[..., ip])

            return cube_values, lnprob, blobs
        else:
            return chain, lnprob, blobs

    def get_all_params(self, delta_lnprob_cut=None, extra_nburn=0, collapse=True):
        """Return sampled parameters, available derived blobs, and labels.

        Parameters
        ----------
        delta_lnprob_cut : float, optional
            High-posterior selection forwarded to :meth:`get_chain`.
        extra_nburn : int, default=0
            Additional stored steps discarded by :meth:`get_chain`.
        collapse : bool, default=True
            Flatten sample axes as in :meth:`get_chain`.

        Returns
        -------
        all_params : ndarray
            Physical sampled parameters, optionally concatenated with the
            derived blobs (``Delta2_star``, ``n_star``, and ``alpha_star`` when
            stored; six columns for legacy chains).
        all_strings : list of str
            LaTeX labels aligned with the trailing axis of ``all_params``.
        lnprob : ndarray
            Log posterior values aligned with the leading sample axes.
        """

        chain, lnprob, blobs = self.get_chain(
            cube=False,
            delta_lnprob_cut=delta_lnprob_cut,
            extra_nburn=extra_nburn,
            collapse=collapse,
        )

        # Blob layouts are prefixes of the legacy order (blob_strings_orig):
        # Delta2_star, n_star[, alpha_star[, f_star, g_star, H0]].
        if blobs.dtype.names is None:
            n_blobs = blobs.shape[-1] if blobs.ndim > chain.ndim - 1 else 0
        else:
            n_blobs = len(blobs.dtype.names)
        return_all = 0 < n_blobs <= len(blob_strings_orig)

        if return_all:
            # Build an array of chain + blobs
            all_params = np.zeros((*chain.shape[:-1], chain.shape[-1] + n_blobs))

            all_params[..., : chain.shape[-1]] = chain
            if blobs.dtype.names is None:
                all_params[..., chain.shape[-1] :] = blobs
            else:
                for ii in range(n_blobs):
                    all_params[..., chain.shape[-1] + ii] = blobs[blob_strings_orig[ii]]

            # Ordered strings for all parameters
            all_strings = self.paramstrings + list(blob_strings[:n_blobs])
        else:
            all_params = chain
            all_strings = self.paramstrings

        return all_params, all_strings, lnprob

    @property
    def save_directory(self):
        """Output folder (``chain_N``), created on first access when output is enabled."""
        pending = self.__dict__.get("_pending_chain_folder")
        if self.__dict__.get("_save_directory") is None and pending is not None:
            self._pending_chain_folder = None
            self._setup_chain_folder(*pending)
        return self.__dict__.get("_save_directory")

    @save_directory.setter
    def save_directory(self, value):
        self._save_directory = value
        if value is not None:
            self._pending_chain_folder = None

    def _setup_chain_folder(self, rootdir=None, subfolder=None):
        """Create a unique numbered directory for fitter output products.

        Parameters
        ----------
        rootdir : str or path-like, optional
            Output root.  Defaults to ``<output root>/chains`` (``get_output_root``).
        subfolder : str or path-like, optional
            Child directory below ``rootdir`` before numbered ``chain_N``
            folders are allocated.

        Returns
        -------
        None
            Sets ``save_directory`` to the newly created path.

        Notes
        -----
        A ``FileExistsError`` during creation is treated as a concurrent
        allocation race and retries the next number.
        """

        if rootdir:
            chain_location = rootdir
        else:
            chain_location = str(get_output_root() / "chains")
        if subfolder:
            # If there is one, check if it exists, if not make it
            subfolder_dir = os.path.join(chain_location, subfolder)
            if not os.path.isdir(subfolder_dir):
                os.makedirs(subfolder_dir)
            base_string = os.path.join(subfolder_dir, "chain_")
        else:
            base_string = os.path.join(chain_location, "chain_")

        # Create a new folder for this chain
        chain_count = 1
        while True:
            sampler_directory = base_string + str(chain_count)
            if os.path.isdir(sampler_directory):
                chain_count += 1
                continue
            else:
                try:
                    os.makedirs(sampler_directory)
                    self.print("Created directory:", sampler_directory)
                    break
                except FileExistsError:
                    self.print("Race condition for:", sampler_directory)
                    # try again after one mili-second
                    time.sleep(0.001)
                    chain_count += 1
                    continue
        self.save_directory = sampler_directory

        return

    def get_best_fit(self, delta_lnprob_cut=None, stat_best_fit="mean"):
        """Summarize the chain or return the stored maximum-likelihood point.

        Parameters
        ----------
        delta_lnprob_cut : float, optional
            High-posterior selection used for mean or median summaries.
        stat_best_fit : {'mean', 'median', 'mle'}, default='mean'
            Summary statistic in unit-cube coordinates.

        Returns
        -------
        ndarray
            Unit-cube parameter vector.

        Raises
        ------
        ValueError
            If ``stat_best_fit`` is unsupported.
        """

        if stat_best_fit == "mean":
            chain, lnprob, blobs = self.get_chain(delta_lnprob_cut=delta_lnprob_cut)
            best_values = np.mean(chain, axis=0)
        elif stat_best_fit == "median":
            chain, lnprob, blobs = self.get_chain(delta_lnprob_cut=delta_lnprob_cut)
            best_values = np.median(chain, axis=0)
        elif stat_best_fit == "mle":
            best_values = self.mle_cube
        else:
            raise ValueError(stat_best_fit + " not implemented")

        return best_values

    _PERSISTED_FIT_ATTRIBUTES = (
        "mle_error_method",
        "mle_flat_prior_curvature",
        "mle_hessian",
        "mle_hessian_rank",
        "mle_covariance_cube",
        "mle_null_modes",
        "mle_covariance",
        "mle_errors",
        "mle_cosmo_errors",
        "mle_cosmo_covariance",
        "mle_cosmo_correlation",
    )

    def _configuration_reference(self):
        """Return configuration provenance needed to reconstruct a fit.

        Returns
        -------
        dict
            The frozen resolved configuration (``config``: every setting,
            programmatic overrides included), the code versions that produced
            the result, and, when the arguments came from a YAML file, its
            path and loader (for information and to detect later changes).
        """

        args = getattr(getattr(self, "like", None), "args", None)
        config_path = getattr(args, "config_path", None)
        return {
            "config": args.to_config(),
            "code_versions": code_versions(),
            "config_path": (
                None if config_path is None else str(Path(config_path).expanduser().resolve())
            ),
            "config_loader": getattr(args, "config_loader", "yaml"),
            "synthetic": bool(getattr(args, "synthetic", False)),
        }

    def _fit_result(self):
        """Serialize state produced by fitting, excluding YAML-derived inputs.

        Returns
        -------
        dict
            MLE cube and chi-squared plus any available persisted error
            products.

        Raises
        ------
        ValueError
            If no fitted MLE state is available.
        """

        if self.mle is None or not hasattr(self, "mle_cube"):
            raise ValueError("No fitted result is available to save")
        result = {
            "mle_cube": np.asarray(self.mle_cube).copy(),
            "mle_physical": self.parameters_from_sampling_point(self.mle_cube),
            "mle_chi2": float(self.mle_chi2),
        }
        for name in self._PERSISTED_FIT_ATTRIBUTES:
            if hasattr(self, name):
                result[name] = copy.deepcopy(getattr(self, name))
        return result

    def _result_payload(self, result_type):
        """Build a versioned result payload around fitted state.

        Parameters
        ----------
        result_type : {'minimizer', 'sampler'}
            Kind of result being serialized.

        Returns
        -------
        dict
            Format-versioned payload with configuration provenance, parameter
            ordering, prior bounds (``parameter_bounds``, used to map the
            unit-cube chain to physical values), the output type of every
            coefficient history (``parameter_otypes``), the number of data points
            (``n_data``), and fitted state.
        """
        return {
            "format_version": 1,
            "result_type": result_type,
            **self._configuration_reference(),
            "parameter_names": list(self.like.free_param_names),
            "parameter_bounds": {
                name: [float(par["min_value"]), float(par["max_value"])]
                for name, par in self.like.free_params.items()
            },
            # output type of each coefficient (log or linear), so restoring
            # under a configuration with another otype converts the values
            "parameter_otypes": parameter_otypes(
                self.like.args, self.like.free_param_names
            ),
            "gaussian_prior_widths": copy.deepcopy(self.like.Gauss_priors),
            "gaussian_prior_centers": copy.deepcopy(self.like.Gauss_priors_mean),
            "n_data": int(
                sum(
                    len(data.full_P1D_kms)
                    if getattr(data, "full_P1D_kms", None) is not None
                    else sum(len(pk) for pk in data.P1D_kms)
                    for data in self.like.data.values()
                )
            ),
            "fit": self._fit_result(),
            # synthetic data: true value of every free parameter (and the
            # star parameters), None for observations
            "truth": copy.deepcopy(getattr(self, "truth", None)),
            "truth_chi2": getattr(self, "truth_chi2", None),
            # offsets added to the stored star parameters (zero: unblinded)
            "blinding": {name: float(value)
                         for name, value in (getattr(self.like, "blind", None) or {}).items()},
            "numerics": self.numerics_metadata(),
        }

    def save_minimizer_results(self):
        """Save a compact YAML-reconstructable minimizer result.

        Returns
        -------
        pathlib.Path
            ``minimizer_results.npy`` inside ``save_directory``.

        Raises
        ------
        ValueError
            If no output directory is configured.

        Notes
        -----
        Missing MLE uncertainties are first computed (``errors.method`` of the
        configuration) so they are included in the saved fit state; if that
        fails (e.g. a best fit that is not locally convex), the best fit is
        saved without them.
        """

        if self.save_directory is None:
            raise ValueError("This fitter has no output directory")
        if not hasattr(self, "mle_cosmo_errors"):
            try:
                self.estimate_mle_errors()
            except ValueError as error:
                # e.g. a best fit that is not locally convex: keep the best fit, without errors
                self.print(f"WARNING: saving the best fit without errors ({error})")
        out_file = Path(self.save_directory) / "minimizer_results.npy"
        payload = self._result_payload("minimizer")
        self.print(f"Saving data to {out_file}")
        np.save(out_file, payload)
        return out_file

    def save_sampler_results(self):
        """Save sampler arrays and a YAML-reconstructable result manifest.

        Returns
        -------
        pathlib.Path
            ``sampler_results.npy`` manifest inside ``save_directory``.

        Raises
        ------
        ValueError
            If no output directory is configured or required chain, blob, or
            log-posterior arrays are unavailable.

        Notes
        -----
        The manifest references separate ``chain.npy``, ``derived.npz``
        (:mod:`cup1d.inference.derived`) and ``lnprob.npy`` assets. Results
        saved before 2026-12-15 have ``blobs.npy`` instead of ``derived.npz``.
        """

        if self.save_directory is None:
            raise ValueError("This fitter has no output directory")
        missing = [
            name for name in ("chain", "blobs", "lnprob") if not hasattr(self, name)
        ]
        if missing:
            raise ValueError(
                "Cannot save sampler results without " + ", ".join(missing)
            )
        from cup1d.inference.derived import save_derived

        if getattr(self, "derived", None) is None:
            # NUTS, or a chain restored from an older result: star parameters only
            names = [n for n in (self.blobs.dtype.names or self.blob_names[: self.blobs.shape[-1]])]
            self.derived = {name: (self.blobs[name] if self.blobs.dtype.names else self.blobs[..., i])
                            for i, name in enumerate(names)}

        directory = Path(self.save_directory).resolve()
        paths = {
            "chain_path": directory / "chain.npy",
            "derived_path": directory / "derived.npz",
            "lnprob_path": directory / "lnprob.npy",
        }
        np.save(paths["chain_path"], self.chain)
        save_derived(paths["derived_path"], self.derived)
        np.save(paths["lnprob_path"], self.lnprob)
        stale = directory / "blobs.npy"
        if stale.is_file():  # from an earlier extraction of this chain
            stale.unlink()

        payload = self._result_payload("sampler")
        # relative to the result file: the folder can be moved (e.g. rsync)
        payload.update({name: path.name for name, path in paths.items()})
        payload["blob_names"] = list(self.blob_names)
        # what the stored chain used (the configuration keeps the configured
        # values; the adaptive rules change them)
        payload["chain_burn_in"] = int(self.nburn)
        payload["chain_thin"] = int(self.thin)
        payload["sampler_diagnostics"] = copy.deepcopy(self.sampler_diagnostics)
        # emcee: (step, walker, parameter); nuts: (draw, chain, parameter), independent
        # chains after warmup (no emcee burn-in or autocorrelation thinning)
        payload["sampler"] = getattr(self, "sampler_name", "emcee")
        payload["chain_axes"] = (["draw", "chain", "parameter"] if payload["sampler"] == "nuts"
                                 else ["step", "walker", "parameter"])
        if payload["sampler"] == "nuts" and getattr(self, "nuts_fields", None) is not None:
            paths["nuts_path"] = directory / "nuts_fields.npz"
            np.savez(paths["nuts_path"], **self.nuts_fields)
            payload["nuts_path"] = paths["nuts_path"].name
        out_file = directory / "sampler_results.npy"
        self.print(f"Saving data to {out_file}")
        np.save(out_file, payload)
        return out_file

    def restore_results(self, payload, result_path):
        """Restore fitted state and optional sampler arrays from a manifest.

        Parameters
        ----------
        payload : mapping
            Version-validated minimizer or sampler result manifest.
        result_path : str or path-like
            Location of that manifest, used to resolve relative asset paths.

        Returns
        -------
        Fitter
            This fitter after state restoration.

        Raises
        ------
        ValueError
            If saved parameter names or MLE shape do not match the
            reconstructed likelihood.

        Notes
        -----
        Coefficients saved with another otype (log or linear) or other prior
        bounds than the current configuration are remapped through their
        physical values, for the MLE (moved inside the current bounds) and the
        chain; the saved error estimates are then not restored.
        """

        expected_names = list(self.like.free_param_names)
        if payload.get("parameter_names") != expected_names:
            raise ValueError(
                "Saved parameter names do not match those reconstructed "
                "from the YAML configuration"
            )
        fit = payload["fit"]
        cube = np.asarray(fit["mle_cube"], dtype=float)
        if cube.shape != (self.ndim,):
            raise ValueError(
                f"Saved MLE has shape {cube.shape}; expected {(self.ndim,)}"
            )
        conversions = self._otype_conversions(payload)
        changed = self._changed_parameters(payload, conversions)
        cube = self._convert_saved_cube(cube, payload, conversions, changed, clip=True)
        # the chi2 of the current likelihood at the saved point (code or
        # configuration may have changed since the result was saved)
        chi2 = float(self.get_chi2(cube))
        saved_chi2 = float(fit["mle_chi2"])
        if abs(chi2 - saved_chi2) > 1e-3:
            warn_once(
                f"chi2 at the saved best fit is {chi2:.4f} with the current code "
                f"and configuration, {saved_chi2:.4f} when it was saved",
                key=("restored_chi2", str(result_path)),
            )
        self.set_mle(cube, chi2)
        if changed:
            # errors were estimated in the saved coordinates; recompute them
            self.print(
                "Saved error estimates are not restored because the otype or "
                "prior bounds of " + ", ".join(sorted(changed)) + " changed"
            )
        else:
            for name in self._PERSISTED_FIT_ATTRIBUTES:
                if name in fit:
                    setattr(self, name, copy.deepcopy(fit[name]))

        result_path = Path(result_path).expanduser().resolve()
        self.save_directory = str(result_path.parent)
        self.results_path = str(result_path)
        self.result_type = payload["result_type"]
        if self.result_type == "sampler":
            from cup1d.inference.derived import load_derived, star_blobs

            for attribute, key in (("chain", "chain_path"), ("lnprob", "lnprob_path")):
                array_path = Path(payload[key]).expanduser()
                if not array_path.is_absolute() or not array_path.exists():
                    # relative name, or an absolute path from another machine
                    array_path = result_path.parent / array_path.name
                setattr(self, attribute, np.load(array_path, allow_pickle=False))
            if "derived_path" in payload:
                self.derived = load_derived(result_path.parent)
                self.blobs = star_blobs(self.derived)
            else:  # results saved before 2026-12-15
                self.derived = None
                self.blobs = np.load(result_path.parent / Path(payload["blobs_path"]).name,
                                     allow_pickle=False)
            if changed:
                self.chain = self._convert_saved_cube(
                    self.chain, payload, conversions, changed
                )
            self.sampler_diagnostics = payload.get("sampler_diagnostics")
            # results saved before NUTS existed are emcee chains
            self.sampler_name = payload.get("sampler", "emcee")
            if self.sampler_name == "nuts" and payload.get("nuts_path"):
                with np.load(result_path.parent / Path(payload["nuts_path"]).name) as fields:
                    self.nuts_fields = {key: fields[key] for key in fields.files}
            if "chain_burn_in" in payload:
                self.nburn = int(payload["chain_burn_in"])
                self.thin = int(payload["chain_thin"])
            # Files saved before blob names were recorded hold six columns in
            # the legacy order.
            if "blob_names" in payload:
                self.blob_names = list(payload["blob_names"])
            elif self.blobs.dtype.names is None and self.blobs.shape[-1] == len(blob_strings_orig):
                self.blob_names = list(blob_strings_orig)
        return self

    def _otype_conversions(self, payload):
        """Return coefficients saved with another otype than configured now.

        Parameters
        ----------
        payload : mapping
            Result manifest. Its ``parameter_otypes`` records the otype of
            every coefficient; files written before it was recorded are
            assumed to use the CM2026 baseline otypes.

        Returns
        -------
        dict
            ``{name: (saved_otype, current_otype)}`` for every free parameter
            whose otype differs.
        """
        saved = payload.get("parameter_otypes")
        current = parameter_otypes(self.like.args, self.like.free_param_names)
        conversions = {}
        for name, otype in current.items():
            if saved is not None:
                old = saved.get(name)
            else:
                old = legacy_otype(split_string(name)[0])
            if old is not None and old != otype:
                conversions[name] = (old, otype)
        if conversions:
            self.print(
                "Converting saved values to the configured otype: "
                + ", ".join(f"{n} ({a} -> {b})" for n, (a, b) in conversions.items())
            )
        return conversions

    def _changed_parameters(self, payload, conversions):
        """Return free parameters whose otype or prior bounds changed since saving.

        Parameters
        ----------
        payload : mapping
            Result manifest with the saved ``parameter_bounds`` (if recorded).
        conversions : mapping
            Output of :meth:`_otype_conversions`.

        Returns
        -------
        set of str
        """
        changed = set(conversions)
        bounds = payload.get("parameter_bounds") or {}
        if not bounds:
            from cup1d.utils.warn_once import warn_once

            warn_once(
                "This result was saved without its prior bounds: its unit-cube "
                "values are mapped with the current priors, which is wrong if "
                "they changed since (e.g. the CM2026 ns prior). Re-save it.",
                key="result-without-parameter-bounds",
            )
        for name, parameter in self.like.free_params.items():
            if name not in bounds:
                continue
            low, high = bounds[name]
            if not (np.isclose(low, parameter["min_value"], rtol=1e-10, atol=0)
                    and np.isclose(high, parameter["max_value"], rtol=1e-10, atol=0)):
                changed.add(name)
        if changed - set(conversions):
            self.print(
                "Prior bounds changed since the result was saved: "
                + ", ".join(sorted(changed - set(conversions)))
            )
        return changed

    def _convert_saved_cube(self, values, payload, conversions, changed=None, clip=False):
        """Map saved unit-cube coordinates to the current parameterization.

        Parameters
        ----------
        values : numpy.ndarray
            Saved unit-cube coordinates with one trailing coordinate per free
            parameter (an MLE or a chain).
        payload : mapping
            Result manifest providing the saved ``parameter_bounds``.
        conversions : mapping
            Output of :meth:`_otype_conversions`.
        changed : iterable of str, optional
            Parameters to remap (otype or bounds changed); defaults to
            ``conversions``.
        clip : bool, default=False
            Move values outside the current bounds onto them (for a best fit
            used as a starting point; chains are left as they are).

        Returns
        -------
        numpy.ndarray
            Coordinates in the current unit cube. Each changed entry is mapped
            to its physical value with the saved bounds, converted to the
            current otype (non-positive linear values become the current lower
            bound of a log coefficient), and mapped back with the current
            bounds.

        Raises
        ------
        ValueError
            If a remap is needed but the manifest has no saved bounds.
        """
        changed = set(conversions) if changed is None else set(changed)
        if not changed:
            return values
        bounds = payload.get("parameter_bounds")
        if bounds is None:
            raise ValueError(
                "Cannot convert otypes of a result saved without "
                "parameter_bounds; rerun the fit"
            )
        values = np.array(values, dtype=float, copy=True)
        names = list(self.like.free_param_names)
        for name in changed:
            ind = names.index(name)
            low, high = bounds[name]
            physical = low + values[..., ind] * (high - low)
            parameter = self.like.free_params[name]
            if name in conversions:
                old, new = conversions[name]
                # exp_soft: the lower bound is ln(A0), so A0 = exp(lower bound)
                physical = convert_otype(
                    physical, old, new, floor=parameter["min_value"],
                    from_soft_floor=float(np.exp(low)) if old == "exp_soft" else None,
                    to_soft_floor=float(np.exp(parameter["min_value"])) if new == "exp_soft" else None,
                )
            if clip:
                physical = np.clip(
                    physical, parameter["min_value"], parameter["max_value"]
                )
            values[..., ind] = (physical - parameter["min_value"]) / (
                parameter["max_value"] - parameter["min_value"]
            )
        return values
