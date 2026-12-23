import numpy as np
import os
import math
import copy
from cup1d.utils.mpi import get_comm
from lace.conventions import canonicalize_unit_keys
from scipy.linalg import block_diag, cho_factor, cho_solve

from cup1d.utils import rebinning
from cup1d.emulator.factory import check_emulator_k_range
from cup1d.theory.emulator_inputs import admissible_inputs

from cup1d.utils.utils import split_string
from cup1d.utils import blinding
from cup1d.utils import ic_files
from cup1d.utils.warn_once import numpy_errors_once
from cup1d.likelihood import parameter as parameter_space
from cup1d.utils.otypes import convert_otype, history_otype, interp_ic_history, legacy_otype, soft_floor
from cup1d.utils.batch import as_columns, row


def emulator_covariance_path(emulator, label=None):
    """File with the relative (leave-one-out) covariance of an emulator.

    Parameters
    ----------
    emulator : object
        Emulator exposing ``emulator_label`` (the internal one, e.g.
        ``CH24_mpgcen_gpr`` for ``lace_mpg``).
    label : str, optional
        Use the covariance of this emulator instead (configuration key
        ``emu_cov_label``), e.g. to compare emulators at a common covariance.

    Returns
    -------
    str
        ``<ForestFlow or LaCE>/data/covariance/l1O_cov_<emulator_label>.npy``.
    """
    own = label is None or label == emulator.emulator_label
    label = emulator.emulator_label if label is None else label
    forestflow_file = getattr(emulator, "forestflow", "forest" in label) if own else "forest" in label
    if forestflow_file:
        import forestflow

        root = os.path.join(os.path.dirname(forestflow.__path__[0]), "data", "covariance")
    else:
        from lace.configuration import get_data_path

        # LaCE's (configurable) data folder
        root = os.path.join(str(get_data_path()), "covariance")
    return os.path.join(root, f"l1O_cov_{label}.npy")


def emulator_error_covariance(l1o_path, names):
    """Emulator covariance as the sum of named error terms (configuration key ``emu_cov_terms``).

    Parameters
    ----------
    l1o_path : str
        Leave-one-out covariance file of the emulator (:func:`emulator_covariance_path`); the terms are in
        ``error_terms_<label>.npz`` next to it.
    names : sequence of str
        Terms to add, from :data:`forestflow.emulator.error_terms.TERMS`.

    Returns
    -------
    dict
        ``zz_zk``, ``k_iMpc_zk``, ``cov_zk`` (the sum) and ``terms`` (``{name: covariance}``).
    """
    from forestflow.emulator.error_terms import sum_terms

    folder, name = os.path.split(l1o_path)
    path = os.path.join(folder, name.replace("l1O_cov_", "error_terms_").replace(".npy", ".npz"))
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{path}: write it with ForestFlow scripts/training_emulators/error_terms.py <label>")
    with np.load(path, allow_pickle=False) as stored:
        terms = {key: stored[key] for key in stored.files}
    return {"zz_zk": terms["zz_zk"], "k_iMpc_zk": terms["k_iMpc_zk"], "cov_zk": sum_terms(terms, names),
            "terms": {name: terms[name] for name in names}}


def emulator_interpolation_weights(z, k_iMpc, emu_z, emu_k_iMpc, *, linear_k=False):
    """Weights mapping data points onto the emulator-covariance grid.

    Parameters
    ----------
    z, k_iMpc : array_like
        Redshift and wavenumber (1/Mpc) of each data point.
    emu_z, emu_k_iMpc : array_like
        Redshift and wavenumber of each entry of the emulator covariance
        (``zz_zk`` and ``k_iMpc_zk``).

    Returns
    -------
    ndarray
        Matrix ``W`` of shape ``(n_data, n_emu)``. Each data point is linearly
        interpolated in redshift between the two bracketing emulator
        redshifts (clamped at the ends), using the nearest emulator
        wavenumber at each of them by default (or linear interpolation
        with ``linear_k=True``), so the projected relative covariance is
        ``W @ cov_zk @ W.T``, positive semidefinite by construction.

    Notes
    -----
    Nearest-redshift matching assigns data at z=2.4 and 2.6 (and 3.4 and
    3.6) to the same emulator redshift (2.5, 3.5) on the 0.25-spaced grid,
    making their emulator errors fully correlated; interpolation avoids it.
    """

    z = np.atleast_1d(np.asarray(z, dtype=float))
    k_iMpc = np.atleast_1d(np.asarray(k_iMpc, dtype=float))
    emu_z = np.asarray(emu_z, dtype=float)
    emu_k_iMpc = np.asarray(emu_k_iMpc, dtype=float)
    grid_z = np.unique(emu_z)
    members = {zz: np.flatnonzero(emu_z == zz) for zz in grid_z}

    weights = np.zeros((z.size, emu_z.size))
    for index, (z_point, k_point) in enumerate(zip(z, k_iMpc)):
        upper = np.searchsorted(grid_z, z_point)
        if upper == 0:
            nodes = [(grid_z[0], 1.0)]
        elif upper == grid_z.size:
            nodes = [(grid_z[-1], 1.0)]
        else:
            z_lo, z_hi = grid_z[upper - 1], grid_z[upper]
            frac = (z_point - z_lo) / (z_hi - z_lo)
            nodes = [(z_lo, 1.0 - frac), (z_hi, frac)]
        for z_node, weight in nodes:
            if weight == 0:
                continue
            candidates = members[z_node]
            if not linear_k:
                nearest = candidates[np.argmin(np.abs(emu_k_iMpc[candidates] - k_point))]
                weights[index, nearest] += weight
                continue
            candidates = candidates[np.argsort(emu_k_iMpc[candidates])]
            k = emu_k_iMpc[candidates]
            hi = np.searchsorted(k, k_point)
            if hi == 0 or hi == len(k):
                weights[index, candidates[0 if hi == 0 else -1]] += weight
            else:
                f = (k_point - k[hi - 1]) / (k[hi] - k[hi - 1])
                weights[index, candidates[hi - 1]] += weight * (1 - f)
                weights[index, candidates[hi]] += weight * f
    return weights





# default posterior floor of rejected points (YAML ``min_log_like``)
MIN_LOG_LIKE = -1e100


def evaluation_grids(rebinning, data=None):
    """Grids on which the theory is evaluated, per data set and redshift.

    Parameters
    ----------
    rebinning : cup1d.utils.rebinning.Rebinning
        Rebinning of the likelihood.
    data : mapping, optional
        The data sets (``{key: data}``); adds their bins to every row.

    Returns
    -------
    list of tuple
        ``(data set, redshift, k_ikms_grid[, k_ikms_data])``: the emulator
        grid (``n_k_emu``) if any, else the fine grid (both span the same
        range), and the data bins.
    """
    rows = []
    for key, zs in rebinning.zs.items():
        grids = rebinning.k_ikms_emu[key] or rebinning.k_ikms[key]
        for iz, (z, k) in enumerate(zip(zs, grids)):
            row = (key, float(z), np.asarray(k))
            if data is not None:
                row += (np.asarray(data[key].k_ikms[iz]),)
            rows.append(row)
    return rows


def _log_det_cov(icov, chol, method):
    """``log det C`` from the Cholesky factor or from ``C^-1`` (no underflow)."""
    if method == "cholesky" and chol is not None:
        return 2 * np.log(np.diag(chol[0])).sum()
    sign, logdet = np.linalg.slogdet(icov)
    return -logdet


def _tile_rows(value, reps, n):
    """Repeat the leading batch axis (length ``n``) of every array ``reps`` times.

    Nested dicts, tuples and lists are traversed; ``None`` and arrays without
    that batch axis (e.g. scalars) are returned unchanged. Row ``i`` of copy
    ``r`` lands at ``r * n + i``, as ``np.tile`` of a column.
    """
    if isinstance(value, dict):
        return {key: _tile_rows(item, reps, n) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_tile_rows(item, reps, n) for item in value)
    if isinstance(value, np.ndarray) and value.ndim >= 1 and value.shape[0] == n:
        return np.concatenate([value] * reps, axis=0)
    return value


def _at_a_time_value(results, iz, name):
    """Best-fit value of ``name`` in redshift bin ``iz`` of an at-a-time file.

    Handles the formats written so far: ``mle`` keyed by parameter name,
    with plain values or ``{"value": ...}`` entries, and older files keyed by
    LaTeX labels in the order of ``pnames``.
    """
    mle = results["mle"][iz]
    if name in mle:
        value = mle[name]
    else:
        names = list(results["pnames"][iz])
        # LaTeX-keyed parameters in pnames order, then the star blobs
        labels = [key for key in mle if key not in ("Delta2_star", "n_star", "alpha_star")]
        if name not in names or len(names) != len(labels):
            raise KeyError(f"{name} not in the at-a-time fit of redshift bin {iz}")
        value = mle[labels[names.index(name)]]
    if isinstance(value, dict):
        value = value["value"]
    return float(value)

class Likelihood(object):
    """Evaluate P1D data likelihoods using a theory prediction and priors.

    The object builds effective data-plus-emulator covariance at construction,
    manages free physical parameters, and exposes prediction, chi-squared, and
    posterior interfaces for inference drivers.
    """

    def __init__(
        self,
        data,
        theory,
        free_param_names=None,
        free_param_limits=None,
        verbose=None,
        cov_factor=1.0,
        prior_Gauss_rms=None,
        emu_cov_type="full",
        covariance_method="inverse",
        min_log_like=None,
        args=None,
        start_from_min=True,
    ):
        """Initialize the native P1D likelihood and fixed data covariance.

        Parameters
        ----------
        data : dict
            Selected P1D data sets keyed by label.
        theory : cup1d.theory.theory.Theory
            Forward model supplying uncontaminated P1D predictions.
        free_param_names : sequence of str, optional
            Free physical parameter names. ``None`` delegates selection to the
            subsequent parameter setup.
        free_param_limits : sequence of tuple, optional
            Lower and upper physical limits in the same order as
            ``free_param_names``.
        verbose : bool, optional
            Print setup diagnostics from the MPI root rank; default: the
            configuration's ``verbose`` (``False`` without ``args``).
        cov_factor : float or mapping, default=1.0
            Factors of the statistical, systematic, emulator and full
            covariance: ``{"z", "val_stat", "val_syst", "val_emu",
            "val_full"}`` per redshift, or one float for all of them.
        prior_Gauss_rms : float, optional
            Fraction of each parameter's uniform width used for Gaussian
            priors. ``None`` instead uses parameter-specific widths or no
            Gaussian prior.
        emu_cov_type : {"diagonal", "block", "full"}, default="full"
            Correlation structure retained from emulator covariance. With
            ``"full"`` and several data sets, the emulator errors of different
            data sets are correlated too (same leave-one-out covariance in
            (z, k)), and their log likelihood is one joint chi2.
        covariance_method : {"inverse", "cholesky"}, default="inverse"
            Numerical representation used for Gaussian contractions.
        min_log_like : float, optional
            Finite floor returned for rejected likelihood evaluations; default:
            ``min_log_like`` of the configuration (-1e100).
        args : cup1d.configuration.args.Args
            Configuration providing rebinning, initial-condition, and related
            native analysis settings.
        start_from_min : bool, default=True
            Load configured initial conditions when their file is present.

        Notes
        -----
        The likelihood sets data covariance once at construction. Its raw
        chi-squared is a data diagnostic; priors are added separately when a
        posterior is evaluated.
        """

        self.rank = get_comm().Get_rank()

        # explicit argument, else the configuration
        if verbose is None:
            verbose = bool(getattr(args, "verbose", False)) if args is not None else False
        self.verbose = verbose
        # explicit argument, else the configuration (null: no Gaussian prior)
        if prior_Gauss_rms is None and args is not None:
            prior_Gauss_rms = getattr(args, "prior_Gauss_rms", None)
        self.prior_Gauss_rms = prior_Gauss_rms
        if np.isscalar(cov_factor):
            # one factor for every covariance term at every redshift
            cov_factor = {"z": np.array([0.0]), **{
                name: np.array([float(cov_factor)])
                for name in ("val_stat", "val_syst", "val_emu", "val_full")
            }}
        self.cov_factor = cov_factor
        self.emu_cov_type = emu_cov_type
        if covariance_method not in {"inverse", "cholesky"}:
            raise ValueError("covariance_method must be 'inverse' or 'cholesky'")
        self.covariance_method = covariance_method
        # explicit argument, else the configuration
        if min_log_like is None:
            min_log_like = getattr(args, "min_log_like", MIN_LOG_LIKE) if args is not None else MIN_LOG_LIKE
        self.min_log_like = float(min_log_like)
        # covariance normalization ln det C in the log likelihood (constant
        # for a fixed covariance; YAML include_logdet)
        self.include_logdet = bool(getattr(args, "include_logdet", False)) if args is not None else False
        self.data = data
        # we only do this for latter save all relevant after fitting the model
        self.args = args

        # set a class containing the rebinned data
        self.Rebin_data = rebinning.Rebinning(
            self.data,
            k_rebin_factor=args.k_rebin_factor,
            n_k_emu=getattr(args, "n_k_emu", None),
            shared_k_grid=getattr(args, "shared_k_grid", True),
            k_rebin_margin=getattr(args, "k_rebin_margin", rebinning.K_REBIN_MARGIN),
        )

        self.theory = theory
        # stop if the data are above the emulator's training k range; warn
        # once if only the evaluation grid around the last bins is, or if it
        # goes below it (extrapolation); the same check as the Cobaya route
        check_emulator_k_range(
            self.theory.emulator, evaluation_grids(self.Rebin_data, self.data),
            self.theory.fid_cosmo["cosmo"].get_dkms_dMpc,
        )
        # Set inverse covariance. We do it here so we can account for emulator error
        self.set_icov()

        # setup parameters
        self.free_param_names = free_param_names
        self.set_free_parameters(free_param_names, free_param_limits)
        # linear coefficients marginalized analytically leave the free
        # parameters (YAML analytic_marg)
        self.set_analytic_marg(getattr(args, "analytic_marg", None) if args is not None else None)
        # sampler blobs: Delta2_star, n_star (+ alpha_star if nrun is free)
        self.theory.set_blob_names(self.free_param_names)
        if verbose and (self.rank == 0):
            print(len(self.free_params), "free parameters")

        self.set_Gauss_priors()

        # TBD (should be hanging from mock), true model (when working with mocks)
        self.set_truth()

        # store model
        self.set_model()

        # blinding offsets of the first data set that requests blinding
        self.blind = blinding.Blinding.from_data(self.data.values())

        # set IC for likelihood: the variation's own file, else the baseline
        # of the same sample and emulator, else the configured file_ic
        if start_from_min and (args.file_ic is not None):
            ic_file = ic_files.resolve_ic_file(args)
            if ic_file is not None:
                if self.rank == 0:
                    tried = ic_files.ic_candidates(args)
                    if ic_file != tried[0]:
                        print(
                            f"No ICs at {tried[0]}; falling back to the next "
                            "available file",
                            flush=True,
                        )
                    print("Loading ICs from", ic_file)
                # At-a-time files store per-redshift fits under "pnames";
                # global files are keyed by parameter name.
                ic_content = np.load(ic_file, allow_pickle=True).item()
                if "pnames" in ic_content:
                    if self.rank == 0:
                        print("Setting ICs from at a time fit")
                    self.set_ic_from_z_at_time(ic_file, verbose=self.verbose)
                else:
                    if self.rank == 0:
                        print("Setting ICs from global fit")
                    self.set_ic_global(ic_file, verbose=self.verbose)
            else:
                if self.rank == 0:
                    tried = "\n".join(f"  {path}" for path in ic_files.ic_candidates(args))
                    print(
                        f"No initial-condition file found, tried:\n{tried}\n"
                        "Starting from the fiducial parameter values instead.\n"
                        "Generate initial conditions with:\n"
                        "  python scripts/create_global_initial_conditions.py <global_opt yaml>\n"
                        "  python scripts/create_at_a_time_initial_conditions.py <at_a_time_global yaml>\n"
                        "or save them from a minimizer run with Analysis.save_global_ic().",
                        flush=True,
                    )

    def set_Gauss_priors(self):
        """Build Gaussian priors aligned with the free-parameter order.

        Returns
        -------
        None
            Sets ``Gauss_priors`` (widths) and ``Gauss_priors_mean``
            (centres), or ``None`` for both when no Gaussian prior is active.

        Notes
        -----
        Widths, by precedence: ``prior_Gauss_rms`` times the flat-prior range
        (every parameter); the top-level ``Gauss_priors`` mapping of the
        configuration (``{parameter: width}``); the parameter's own
        ``Gauss_priors_width``. The centres are the parameter values when the
        priors are built, before any initial condition replaces them, so a
        previous fit to the same data never becomes the prior.

        Raises
        ------
        ValueError
            If the ``Gauss_priors`` mapping names a parameter that is not free.
        """
        by_name = getattr(self.args, "Gauss_priors", None) or {}
        unknown = set(by_name) - set(self.free_params)
        if unknown:
            raise ValueError(f"Gauss_priors for parameters that are not free: {sorted(unknown)}")
        widths = np.full(len(self.free_params), np.inf)
        for ii, (name, parameter) in enumerate(self.free_params.items()):
            if self.prior_Gauss_rms is not None:
                widths[ii] = self.prior_Gauss_rms * (parameter["max_value"] - parameter["min_value"])
            elif name in by_name and by_name[name] is not None:
                widths[ii] = by_name[name]
            elif parameter["Gauss_priors_width"] is not None:
                widths[ii] = parameter["Gauss_priors_width"]
        if np.all(np.isinf(widths)):
            self.Gauss_priors = None
            self.Gauss_priors_mean = None
        else:
            self.Gauss_priors = widths
            self.Gauss_priors_mean = np.asarray(
                [parameter["value"] for parameter in self.free_params.values()], dtype=float
            )

    def set_icov(self, emulator_covariance=None, fiducial_conversion=None):
        """Build effective P1D covariance, Cholesky factors, and inverses.

        Returns
        -------
        None
            Sets per-redshift and, where provided, full-vector covariance,
            inverse-covariance, Cholesky, and emulator-covariance dictionaries
            keyed by data-set label.

        Raises
        ------
        numpy.linalg.LinAlgError
            If a scaled data-plus-emulator covariance is not positive definite.

        Notes
        -----
        The emulator bundle is loaded from ForestFlow for labels containing
        ``'forest'`` and from LaCE otherwise. Its relative covariance is
        projected to each data grid using the fiducial velocity conversion;
        ``emu_cov_type`` selects diagonal, within-redshift block, or full
        redshift-and-wavenumber correlations.
        """

        if (emulator_covariance is None) != (fiducial_conversion is None):
            raise ValueError(
                "emulator_covariance and fiducial_conversion must be supplied together"
            )
        if emulator_covariance is None:
            full_path = emulator_covariance_path(
                self.theory.emulator, getattr(self.args, "emu_cov_label", None)
            )
            error_terms = getattr(self.args, "emu_cov_terms", None)
            # arinyo_direct has no emulator: its covariance is set to zero below, only the grid is read
            if error_terms is not None and getattr(self.theory.emulator, "label", None) != "arinyo_direct":
                emu_cov = emulator_error_covariance(full_path, error_terms)
            else:
                # covariance files written before the k_iMpc convention store k_Mpc_zk
                emu_cov = canonicalize_unit_keys(np.load(full_path, allow_pickle=True).item())
            fiducial_conversion = self.theory.fid_cosmo["cosmo"].get_dkms_dMpc
        else:
            emu_cov = emulator_covariance
        if getattr(self.theory.emulator, "label", None) == "arinyo_direct":
            # no emulator: no emulator covariance (user decision 2026-12-18); the zero
            # covariance keeps every block (per z, full, cross terms) consistent
            emu_cov = dict(emu_cov, cov_zk=np.zeros_like(np.asarray(emu_cov["cov_zk"])))
        # contains:
        # dict_save["zz"] = zz
        # dict_save["k_iMpc"] = k_iMpc
        # cross-k
        # dict_save["k_iMpc_k"] = k_iMpc_k
        # dict_save["cov_k"] = cov
        # cross-zk
        # dict_save["zz_zk"] = zz_zk
        # dict_save["k_iMpc_zk"] = k_iMpc_k
        # dict_save["cov_zk"] = cov

        # split in redshifts
        self.icov_P1D_kms = {}
        self.chol_P1D_kms = {}
        self.cov_P1D_kms = {}
        self.cov_emu_P1D_kms = {}
        # all redshifts together, for full Pk
        self.full_icov_P1D_kms = {}
        self.full_chol_P1D_kms = {}
        self.full_cov_P1D_kms = {}
        self.emu_full_cov_P1D_kms = {}
        # per data set: (interpolation weights, emulator scale, val_full factor)
        # of the full emulator covariance, for the cross terms between data sets
        self._emu_full_projection = {}
        self._emu_cov_zk = None

        # Iterate over both datasets: main dataset (idata = 0) and additional dataset (idata = 1)
        by_dataset = getattr(self.args, "cov_factor_by_dataset", None) if hasattr(self, "args") else None
        if by_dataset is not None and set(by_dataset) - self.data.keys():
            raise ValueError(f"Unknown covariance datasets: {set(by_dataset) - self.data.keys()}")
        for key in self.data:
            cov_factor = self.cov_factor
            if by_dataset is not None:
                from cup1d.configuration.cm2026 import _expand_cov_factor

                z = cov_factor["z"]
                factors = by_dataset.get(key, {})
                names = ("val_stat", "val_syst", "val_emu", "val_full")
                if set(factors) - set(names):
                    raise ValueError(f"Unknown covariance factors for {key}: {set(factors) - set(names)}")
                cov_factor = {"z": z, **{
                    name: _expand_cov_factor(factors.get(name, 1.0), len(z), f"{key}.{name}")
                    for name in names
                }}
            data = self.data[key]
            # initialize, to store the results for different redshifts
            icov_P1D_kms = []
            chol_P1D_kms = []
            cov_P1D_kms = []
            cov_emu_P1D_kms = []

            # smooth P1D scaling the relative emulator covariance: spline of the measurement
            # (data), Lyman-alpha-only P1D or spline of the synthetic P1D (mocks, forecasts:
            # emu_cov_p1d)
            if data.P1Dsmooth_kms is not None:
                pksmooth = data.P1Dsmooth_kms
            else:
                pksmooth = data.P1D_kms

            # Total number of k values across all redshifts
            nks = 0
            for ii in range(len(data.z)):
                nks += len(data.P1D_kms[ii])

            # Process each redshift bin
            emu_cov_blocks = []
            emu_weights = []
            for ii in range(len(data.z)):
                # Copy the covariance matrix for the current redshift bin
                cov_stat = data.cov_stat_P1D_kms[ii].copy()
                cov_syst = data.cov_P1D_kms[ii] - cov_stat

                # inflate errors
                ind = np.argmin(np.abs(cov_factor["z"] - data.z[ii]))
                # inflate errors stat
                cov_stat *= cov_factor["val_stat"][ind] ** 2
                # inflate errors syst
                cov_syst *= cov_factor["val_syst"][ind] ** 2
                emu_cov_factor = cov_factor["val_emu"][ind] ** 2

                # Full covariance after inflating errors
                cov = cov_stat + cov_syst
                # Set emulator covariance, we stored relative difference
                # also add emulator covariance to stat + syst covariance

                # data k_ikms to Mpc
                dkms_diMpc = fiducial_conversion(data.z[ii])
                k_iMpc = data.k_ikms[ii] * dkms_diMpc

                # relative emulator covariance interpolated in z to this
                # redshift, rescaled by the smooth P1D since it stores the
                # relative error
                if getattr(getattr(self, "args", None), "emu_cov_bin_average", False):
                    fine = self.Rebin_data.k_ikms[key][ii] * dkms_diMpc
                    fine_weights = emulator_interpolation_weights(
                        np.full(fine.size, data.z[ii]), fine, emu_cov["zz_zk"],
                        emu_cov["k_iMpc_zk"], linear_k=True,
                    )
                    weights = self.Rebin_data._weights(key)[ii] @ fine_weights
                else:
                    weights = emulator_interpolation_weights(
                        np.full(k_iMpc.shape[0], data.z[ii]), k_iMpc,
                        emu_cov["zz_zk"], emu_cov["k_iMpc_zk"],
                    )
                emu_weights.append(weights)
                rel_emu_cov = weights @ emu_cov["cov_zk"] @ weights.T
                add_emu_cov_kms = (
                    rel_emu_cov
                    * np.outer(pksmooth[ii], pksmooth[ii])
                    * emu_cov_factor
                )
                if self.emu_cov_type == "diagonal":
                    add_emu_cov_kms = np.diag(np.diag(add_emu_cov_kms))
                cov += add_emu_cov_kms

                emu_cov_blocks.append(add_emu_cov_kms)

                # inflate errors full
                ind = np.argmin(np.abs(cov_factor["z"] - data.z[ii]))
                cov *= cov_factor["val_full"][ind] ** 2

                # Factor once. Cholesky is used directly by the likelihood when
                # requested; keep the inverse for established diagnostic APIs.
                try:
                    chol_P1D_kms.append(cho_factor(cov, lower=True, check_finite=False))
                except np.linalg.LinAlgError as error:
                    raise np.linalg.LinAlgError(
                        f"Covariance for data set {key!r}, z={data.z[ii]:.3f} is not positive definite"
                    ) from error
                icov_P1D_kms.append(np.linalg.inv(cov))
                cov_P1D_kms.append(cov)
                cov_emu_P1D_kms.append(add_emu_cov_kms)

            self.icov_P1D_kms[key] = icov_P1D_kms
            self.chol_P1D_kms[key] = chol_P1D_kms
            self.cov_P1D_kms[key] = cov_P1D_kms
            self.cov_emu_P1D_kms[key] = cov_emu_P1D_kms

            # Process the full power spectrum data if available
            if data.full_P1D_kms is not None:
                # inflate errors
                cov_stat = data.full_cov_stat_P1D_kms.copy()
                cov_syst = data.full_cov_P1D_kms - cov_stat
                # inflation factor of each point: the cov_factor redshift closest to it
                infl_index = np.argmin(
                    np.abs(
                        np.asarray(cov_factor["z"])[None, :]
                        - np.asarray(data.full_zs)[:, None]
                    ),
                    axis=1,
                )
                fact = np.asarray(cov_factor["val_stat"])[infl_index]
                cov_stat *= np.outer(fact, fact)
                fact = np.asarray(cov_factor["val_syst"])[infl_index]
                cov_syst *= np.outer(fact, fact)
                cov = cov_stat + cov_syst
                # diagonal emu, already inflated
                if self.emu_cov_type == "diagonal":
                    diag_emu_cov = []
                    for ii in range(len(emu_cov_blocks)):
                        diag_emu_cov.append(np.diag(emu_cov_blocks[ii]))
                    full_emu_cov = np.concatenate(diag_emu_cov)
                    ind = np.diag_indices_from(cov)
                    cov[ind] += full_emu_cov
                # block emu, already inflated
                elif self.emu_cov_type == "block":
                    full_emu_cov = block_diag(*emu_cov_blocks)
                    cov += full_emu_cov
                # full emu
                else:
                    # The emulator covariance stores errors relative to the
                    # smooth P1D, so rescale by the smooth data P1D (as in the
                    # per-redshift blocks), not by the noisy measurement.
                    full_pksmooth = np.concatenate(pksmooth)
                    full_k_check = np.concatenate(data.k_ikms)
                    full_z_check = np.concatenate(
                        [np.full(len(k), z) for k, z in zip(data.k_ikms, data.z)]
                    )
                    if (
                        full_pksmooth.shape != data.full_P1D_kms.shape
                        or not np.allclose(full_k_check, data.full_k_ikms)
                        or not np.allclose(full_z_check, data.full_zs)
                    ):
                        raise ValueError(
                            "Per-redshift smooth P1D does not align with the full "
                            "data vector; cannot build the full emulator covariance"
                        )
                    weights = np.vstack(emu_weights)
                    infl_index = np.argmin(
                        np.abs(
                            np.asarray(cov_factor["z"])[None, :]
                            - np.asarray(data.full_zs)[:, None]
                        ),
                        axis=1,
                    )
                    scale = (
                        full_pksmooth * cov_factor["val_emu"][infl_index]
                    )
                    full_emu_cov = (
                        weights @ emu_cov["cov_zk"] @ weights.T
                    ) * np.outer(scale, scale)
                    self._emu_full_projection[key] = [weights, scale]
                    self._emu_cov_zk = emu_cov["cov_zk"]

                    cov += full_emu_cov

                # inflate errors full
                fact = np.asarray(cov_factor["val_full"])[infl_index]
                cov = cov * np.outer(fact, fact)

                try:
                    self.full_chol_P1D_kms[key] = cho_factor(cov, lower=True, check_finite=False)
                except np.linalg.LinAlgError as error:
                    raise np.linalg.LinAlgError(
                        f"Full covariance for data set {key!r} is not positive definite"
                    ) from error
                self.full_icov_P1D_kms[key] = np.linalg.inv(cov)
                self.full_cov_P1D_kms[key] = cov
                self.emu_full_cov_P1D_kms[key] = full_emu_cov
                if key in self._emu_full_projection:
                    fact_full = np.asarray([
                        cov_factor["val_full"][np.argmin(np.abs(cov_factor["z"] - z))]
                        for z in data.full_zs])
                    self._emu_full_projection[key].append(fact_full)

        # ExternalP1DLikelihood calls set_icov unbound: no extra covariance or
        # joint data vector there (it keeps one chi2 per data set)
        if isinstance(self, Likelihood):
            self._add_extra_covariance(getattr(self.args, "extra_cov_file", None))
            self._build_joint_covariance()

    def _emulator_cross_covariance(self, key0, key1):
        """Emulator covariance between the full data vectors of two data sets.

        The leave-one-out emulator error is a function of (z, k), not of the
        data set: two data sets measuring the same (z, k) share it. Same
        projection as the full emulator covariance of one data set
        (``W0 cov_zk W1^T`` times the smooth P1D and the inflation factors).
        """
        w0, s0, f0 = self._emu_full_projection[key0]
        w1, s1, f1 = self._emu_full_projection[key1]
        return (w0 @ self._emu_cov_zk @ w1.T) * np.outer(s0 * f0, s1 * f1)

    def _build_joint_covariance(self):
        """Joint covariance of several data sets: one chi2 over all of them.

        Cross blocks: the emulator covariance between data sets (``"full"``
        emulator covariance) plus the extra covariance between them
        (``extra_cov_file``, e.g. cosmic variance of a mock). Diagonal blocks:
        each data set's full covariance (emulator and extra blocks included).
        """
        from scipy.linalg import block_diag

        extra_cross = getattr(self, "_extra_cross", {}) or {}
        emu_keys = [key for key in self.data if key in self._emu_full_projection]
        labels = list(dict.fromkeys(
            list(getattr(self, "_extra_labels", None) or [])
            + (emu_keys if len(emu_keys) > 1 else [])))
        if len(labels) < 2:
            return
        sizes = [len(self.data[key].full_P1D_kms) for key in labels]
        edges = np.concatenate([[0], np.cumsum(sizes)])
        joint = block_diag(*[self.full_cov_P1D_kms[key] for key in labels])
        for i0, k0 in enumerate(labels):
            for i1, k1 in enumerate(labels):
                if i0 == i1:
                    continue
                block = np.zeros((sizes[i0], sizes[i1]))
                if k0 in self._emu_full_projection and k1 in self._emu_full_projection:
                    block += self._emulator_cross_covariance(k0, k1)
                if (k0, k1) in extra_cross:
                    block += extra_cross[(k0, k1)]
                joint[edges[i0]:edges[i0 + 1], edges[i1]:edges[i1 + 1]] = block
        self.joint_keys = labels
        self.joint_cov_P1D_kms = joint
        try:
            self.joint_chol_P1D_kms = cho_factor(joint, lower=True, check_finite=False)
        except np.linalg.LinAlgError as error:
            raise np.linalg.LinAlgError("Joint covariance of the data sets is not positive definite") from error
        self.joint_icov_P1D_kms = np.linalg.inv(joint)

    def _add_extra_covariance(self, path):
        """Add an extra covariance of the data vectors (YAML ``extra_cov_file``).

        The file (``.npz``, e.g. the cosmic-variance covariance of a simulation
        mock from ``scripts/validation/cosmic_variance/cv_covariance.py``)
        holds ``cov`` over the concatenated full data vectors of the data sets
        ``data_labels`` (``sizes`` entries each, ordered as ``full_zs`` and
        ``full_k_ikms``). Each diagonal block is added to the per-redshift and
        full covariances of its data set (after the ``cov_factor`` inflation).
        With several data sets, the cross-covariance between them is kept
        (joint chi2, see :meth:`_build_joint_covariance`).
        """
        from scipy.linalg import block_diag

        self.extra_cov_P1D_kms = {}
        self.joint_keys = None
        self._extra_labels, self._extra_cross = None, {}
        if not path:
            return
        extra = np.load(os.path.expandvars(os.path.expanduser(str(path))), allow_pickle=False)
        labels = [str(label) for label in extra["data_labels"]]
        missing = [label for label in labels if label not in self.data]
        if missing:
            raise ValueError(f"extra_cov_file {path}: data sets {missing} are not in the likelihood")
        edges = np.concatenate([[0], np.cumsum(extra["sizes"])])
        if edges[-1] != extra["cov"].shape[0]:
            raise ValueError(f"extra_cov_file {path}: sizes do not match cov")
        for ii, key in enumerate(labels):
            data = self.data[key]
            sl = slice(edges[ii], edges[ii + 1])
            if (
                data.full_P1D_kms is None
                or len(data.full_P1D_kms) != edges[ii + 1] - edges[ii]
                or not np.allclose(extra["full_zs"][sl], data.full_zs)
                or not np.allclose(extra["full_k_ikms"][sl], data.full_k_ikms, rtol=1e-6)
            ):
                raise ValueError(
                    f"extra_cov_file {path}: data vector of {key!r} differs from the file (z, k grids)"
                )
            block = np.asarray(extra["cov"][sl, sl], dtype=float)
            self.extra_cov_P1D_kms[key] = block
            start = 0
            for iz in range(len(data.z)):
                n_k = len(data.P1D_kms[iz])
                sub = block[start:start + n_k, start:start + n_k]
                start += n_k
                cov = self.cov_P1D_kms[key][iz] + sub
                self.cov_P1D_kms[key][iz] = cov
                self.chol_P1D_kms[key][iz] = cho_factor(cov, lower=True, check_finite=False)
                self.icov_P1D_kms[key][iz] = np.linalg.inv(cov)
            cov = self.full_cov_P1D_kms[key] + block
            self.full_cov_P1D_kms[key] = cov
            self.full_chol_P1D_kms[key] = cho_factor(cov, lower=True, check_finite=False)
            self.full_icov_P1D_kms[key] = np.linalg.inv(cov)
        if len(labels) > 1:
            # cross-covariance between data sets of the same simulation;
            # the joint covariance is assembled in _build_joint_covariance
            self._extra_labels = labels
            for i0, k0 in enumerate(labels):
                for i1, k1 in enumerate(labels):
                    if i0 != i1:
                        self._extra_cross[(k0, k1)] = np.asarray(
                            extra["cov"][edges[i0]:edges[i0 + 1], edges[i1]:edges[i1 + 1]], dtype=float)

    def set_free_parameters(self, free_param_names, free_param_limits):
        """Select and optionally limit theory parameters for likelihood fitting.

        Parameters
        ----------
        free_param_names : sequence of str
            Theory parameter names retained as free likelihood coordinates.
        free_param_limits : sequence of tuple, optional
            Physical ``(min_value, max_value)`` overrides in matching order.

        Returns
        -------
        None
            Sets ordered ``free_params`` and ``free_param_names`` attributes.

        Raises
        ------
        ValueError
            If limits have the wrong length or a requested name is absent from
            the theory parameter definitions.
        """

        if free_param_limits is not None and len(free_param_limits) != len(
            free_param_names
        ):
            raise ValueError("wrong number of parameter limits")

        parameters = self.theory.get_parameters()
        self.free_params = {}
        for index, name in enumerate(free_param_names):
            if name not in parameters:
                raise ValueError(f"Could not find free parameter {name} in theory")
            parameter = copy.deepcopy(parameters[name])
            if free_param_limits is not None:
                parameter["min_value"], parameter["max_value"] = (
                    free_param_limits[index]
                )
            if not (np.isfinite(parameter["min_value"]) and np.isfinite(parameter["max_value"])):
                raise ValueError(
                    f"free parameter {name} has no flat prior bounds: set cosmo_priors.{name} "
                    "in the configuration"
                )
            self.free_params[name] = parameter

        self.free_param_names = list(self.free_params)
        if self.verbose and self.rank == 0:
            print(f"likelihood setup with {len(self.free_params)} free parameters")

    def set_truth(self):
        """Store compatible mock-data truth in physical and unit-cube forms.

        Returns
        -------
        None
            Sets ``truth`` to ``None`` for observations or to simulation truth
            plus compatible free-parameter and compressed-cosmology values.

        Notes
        -----
        IGM truth coefficients are only assigned when the simulation IGM
        history matches the fiducial one; otherwise they are NaN (not
        comparable). Contaminant and systematic coefficients of interpolated
        families are the true history at the nodes of the fit, in the fitted
        parametrization (:meth:`_true_coefficients`; exact when the fit has the
        truth's nodes, a projection otherwise); pivot families take the
        fiducial values of the fit.
        """

        # access true cosmology used in mock data
        primary_data = next(iter(self.data.values()))
        if not hasattr(primary_data, "truth"):
            if self.rank == 0:
                print("will not store truth, working with real data")
            self.truth = None
            return

        self.truth = {}
        for par in primary_data.truth:
            self.truth[par] = primary_data.truth[par]

        equal_IGM = self._truth_igm_is_fiducial(primary_data.truth["igm"])

        # truth of every free parameter: the cosmology of the simulation;
        # the other coefficients are those of the fiducial model of the fit
        # (the true theory has its own nodes and parametrization, so its
        # coefficients cannot be matched by name). This is the truth when the
        # fiducial IGM is the true one (else the IGM coefficients are NaN: not
        # comparable) and the fiducial contaminants and systematics are the
        # true ones, e.g. null in both (mocks and forecasts set them so).
        self.truth["like_params"] = {}
        self.truth["like_params_cube"] = {}
        pname2 = {"As": "Delta2_star", "ns": "n_star", "nrun": "alpha_star"}
        igm_prefixes = ("tau_eff", "sigT_kms", "gamma", "kF_kms", "kF_filt_kms", "u0_eV_per_mp")
        true_coefficients = self._true_coefficients()
        for name, parameter in self.free_params.items():
            if name in pname2:
                value = self.truth["cosmo"][name]
                self.truth["like_params"][pname2[name]] = self.truth["linP"][pname2[name]]
            elif name.startswith(igm_prefixes):
                value = parameter["value"] if equal_IGM else np.nan
            else:
                value = true_coefficients.get(name, parameter["value"])
            self.truth["like_params"][name] = float(value)
            self.truth["like_params_cube"][name] = (
                parameter_space.value_in_cube(self.free_params, name, value)
                if np.isfinite(value) else np.nan
            )

    def _true_coefficients(self):
        """Truth of the fitted contaminant and systematic coefficients (synthetic data).

        The true models (``true_cont``, ``true_syst``, each family with the truth's own nodes) are
        evaluated at the nodes of every interpolated family of the fit and converted to its
        parametrization (otype, soft floor). Pivot families are left out.

        Returns
        -------
        dict
            ``{parameter name: value}``; empty without a true configuration.
        """
        from cup1d.likelihood.parameters import true_free_parameters
        from cup1d.models.contaminants.model_contaminants import Contaminants
        from cup1d.models.contaminants.model_systematics import Systematics

        args = getattr(self, "args", None)
        if args is None or getattr(args, "true_cont", None) is None:
            return {}
        names = true_free_parameters(args, list(self.free_params))
        true_cont = Contaminants(free_param_names=names, pars_cont=args.true_cont,
                                 ic_correction=getattr(args, "ic_correction", None))
        true_syst = Systematics(free_param_names=names, pars_syst=args.true_syst)

        def submodels(cont, syst):
            models = list(cont.metal_models.values()) + [cont.hcd_model, syst.resolution_model]
            return {family: model for model in models for family in getattr(model, "list_coeffs", [])}

        fit = submodels(self.theory.model_cont, self.theory.model_syst)
        true = submodels(true_cont, true_syst)
        out = {}
        for name in self.free_params:
            family, index = split_string(name)
            if family not in fit or family not in true:
                continue
            props = fit[family].prop_coeffs
            ztype = props.get(family + "_ztype", "")
            if not str(ztype).startswith("interp"):
                continue
            znode = float(np.atleast_1d(props[family + "_znodes"])[int(index)])
            amplitude = float(np.atleast_1d(true[family].get_value(family, znode))[0])
            out[name] = float(convert_otype(amplitude, "const", props.get(family + "_otype"),
                                            to_soft_floor=soft_floor(props, family)))
        return out

    # truth["igm"] key -> key of igm_at_point, and the conversion of the truth value
    _TRUTH_IGM = {"tau_eff": ("mF", lambda tau: np.exp(-tau)), "sigT_kms": ("sigT_kms", None),
                  "gamma": ("gamma", None), "kF_kms": ("kF_kms", None)}

    def _truth_igm_is_fiducial(self, truth_igm, rtol=1e-3):
        """Whether the mock's IGM histories equal the fiducial ones of the fit.

        The fiducial histories (``model_igm`` at the fiducial values of the
        free parameters) are evaluated at the redshifts of ``truth_igm`` and
        compared quantity by quantity (mean flux, sigT_kms, gamma, kF_kms) to
        ``rtol``; non-finite truth values are skipped. Before 2026-12-10 the
        comparison used ``model_igm.fid_igm``, whose only common key with the
        truth is ``z``, so every mock counted as having the fiducial IGM
        (problem #23).
        """
        from cup1d.postprocessing.fit.igm import igm_at_point

        z = np.asarray(truth_igm["z"], dtype=float)
        point = {name: par["value"] for name, par in self.free_params.items()}
        fid = igm_at_point(self.theory.model_igm, point, z)
        compared = 0
        for key, (fkey, convert) in self._TRUTH_IGM.items():
            if key not in truth_igm or fkey not in fid:
                continue
            true = np.asarray(truth_igm[key], dtype=float)
            true = convert(true) if convert else true
            model = np.asarray(fid[fkey], dtype=float).reshape(-1)
            ok = np.isfinite(true) & np.isfinite(model)
            if not ok.any():
                continue
            compared += 1
            if not np.allclose(model[ok], true[ok], rtol=rtol, atol=0):
                return False
        return compared > 0

    def set_model(self):
        """Store fiducial cosmology, IGM, free-parameter, and linP metadata.

        Returns
        -------
        None
            Builds the ``fid`` dictionary used by result and diagnostic code.
        """

        self.fid = {}

        sim_cosmo = self.theory.fid_cosmo["cosmo"]
        background = sim_cosmo.get_background_params()
        primordial = sim_cosmo.get_primordial_params()

        self.fid["cosmo"] = {
            "ombh2": background["ombh2"],
            "omch2": background["omch2"],
            "As": primordial["As"],
            "ns": primordial["ns"],
            "nrun": primordial["nrun"],
            "H0": sim_cosmo.get_H0(),
            "mnu": sim_cosmo.get_mnu(),
        }

        blob = self.theory.fid_cosmo["linP_params"]

        self.fid["igm"] = self.theory.model_igm.fid_igm
        self.fid["fit"] = {}
        self.fid["fit_cube"] = {}
        self.fid["linP"] = {}

        pname2 = {"As": "Delta2_star", "ns": "n_star", "nrun": "alpha_star"}
        for name, parameter in self.free_params.items():
            self.fid["fit"][name] = parameter["value"]
            self.fid["fit_cube"][name] = parameter_space.value_in_cube(self.free_params, name, parameter["value"])
            if (name == "As") | (name == "ns") | (name == "nrun"):
                self.fid["fit"][pname2[name]] = blob[pname2[name]]
                self.fid["linP"][pname2[name]] = blob[pname2[name]]

    def get_P1D_kms(
        self,
        parameters=None,
        return_covar=False,
        return_blob=False,
        return_emu_params=False,
        apply_hull=True,
        remove=None,
    ):
        """Compute theoretical P1D in km/s using the canonical public name.

        Parameters
        ----------
        parameters : mapping, optional
            Physical free-parameter values.
        return_covar, return_blob, return_emu_params : bool, default=False
            Forward requested auxiliary theory products.
        apply_hull : bool, default=True
            Reject predictions outside the emulator admission hull.
        remove : sequence of str, optional
            Contaminant contributions omitted from the prediction.

        Returns
        -------
        tuple or None
            Same result as :meth:`get_p1d_kms`.
        """
        return self.get_p1d_kms(
            parameters=parameters,
            return_covar=return_covar,
            return_blob=return_blob,
            return_emu_params=return_emu_params,
            apply_hull=apply_hull,
            remove=remove,
        )

    def _dataset_params(self, key, like_params):
        """Drop resolution-systematic parameters for data sets without them.

        Parameters
        ----------
        key : str
            Data label of the data set being predicted.
        like_params : mapping
            Scalar or columnar physical parameter values.

        Returns
        -------
        mapping
            ``like_params`` unchanged when the resolution correction applies
            to ``key`` (``args.syst_data_labels``; null: the DESI data sets);
            otherwise a copy without
            ``R_coeff_*`` entries, so the theory applies no resolution
            correction to this data set.
        """
        from cup1d.models.observation import dataset_nuisance

        return dataset_nuisance(key, like_params, getattr(self.args, "syst_data_labels", None),
                                getattr(self.args, "synth_cov_label", None))

    def _group_params(self, keys, like_params):
        """Parameters for the contaminated P1D of a group of data sets.

        A single data set keeps its own parameters. A group sharing a fine
        grid is evaluated without ``R_coeff_*``; each data set then applies
        its own resolution correction (:meth:`_dataset_fine_p1d`).
        """
        from cup1d.models.observation import without_resolution

        if len(keys) == 1:
            return self._dataset_params(keys[0], like_params)
        return without_resolution(like_params)

    def _dataset_fine_p1d(self, keys, key, p1ds, like_params):
        """Fine-grid P1D of data set ``key`` from its group's contaminated P1D.

        Parameters
        ----------
        keys : list
            The group (:attr:`Rebinning.groups`).
        key : hashable
            Data set within it.
        p1ds : list of ndarray
            Group P1D on the shared fine grid, scalar or columnar rows.
        like_params : mapping
            Scalar values or columns.

        Returns
        -------
        list of ndarray
            ``p1ds`` times the data set's resolution correction (the last
            factor of the observation model), or ``p1ds`` for one data set.
        """
        from cup1d.models.observation import apply_resolution

        if len(keys) == 1:
            return p1ds
        return apply_resolution(
            self.theory.model_syst, np.atleast_1d(self.Rebin_data.zs[key]),
            self.Rebin_data.k_ikms[key], p1ds, self._dataset_params(key, like_params))

    def _emulator_inputs_per_dataset(self, like_params):
        """Evaluate emulator inputs once and slice them for every data set.

        Parameters
        ----------
        like_params : mapping
            Scalar physical parameter values, or columns of shape
            ``(n_batch,)``.

        Returns
        -------
        dict
            ``{key: (emu_call, dkms_diMpc, blob)}`` for each data set (blobs are
            ``(n_batch, n_blob)`` for columnar input), as
            :meth:`Theory.get_emulator_calls` would return for that data
            set's redshifts. The union inputs are kept in
            ``self._union_emulator_call`` and ``self._union_dkms_diMpc`` for
            :meth:`_emulator_p1d_per_dataset`.

        Notes
        -----
        Exact: every emulator input is a pointwise function of redshift for
        a given parameter point, and the blob depends on cosmology only.
        """
        z_union = np.unique(np.concatenate(
            [np.atleast_1d(zs) for zs in self.Rebin_data.zs.values()]
        ))
        emu_call, dkms_diMpc, blob = self.theory.get_emulator_calls(
            z_union, like_params=like_params, return_dkms_diMpc=True, return_blob=True
        )
        self._union_emulator_call = emu_call
        dkms_diMpc = np.asarray(dkms_diMpc)
        self._union_dkms_diMpc = dkms_diMpc
        out = {}
        for key, zs in self.Rebin_data.zs.items():
            zs = np.atleast_1d(zs)
            index = np.searchsorted(z_union, zs)
            # the last axis is redshift for scalar (n_z,) and batched
            # (n_batch, n_z) inputs alike
            out[key] = (
                {name: np.asarray(values)[..., index] for name, values in emu_call.items()},
                dkms_diMpc[..., index],
                blob,
            )
        return out

    def _union_emulator_grid(self):
        """Return the union redshift/k grid on which the emulator is evaluated.

        Returns
        -------
        z_union : ndarray
            Sorted unique redshifts of all data sets.
        k_union : list of ndarray
            Per union redshift, the concatenation of every data set's emulator
            grid in ``s / km`` (``k_ikms_emu`` when set, else ``k_ikms``).
        slices : dict
            ``{key: [(iu, start, stop), ...]}``, one entry per data-set
            redshift, locating its grid inside ``k_union[iu]``.

        Notes
        -----
        The data grids are fixed, so the result is computed once and cached.
        """
        if getattr(self, "_union_grid", None) is not None:
            return self._union_grid
        z_union = np.unique(np.concatenate(
            [np.atleast_1d(zs) for zs in self.Rebin_data.zs.values()]
        ))
        rows = [[] for _ in z_union]
        lengths = np.zeros(len(z_union), dtype=int)
        slices = {}
        # an identical row (shared fine grid) is evaluated once
        seen = [{} for _ in z_union]
        for key, zs in self.Rebin_data.zs.items():
            k_emu = self.Rebin_data.k_ikms_emu[key]
            k_list = self.Rebin_data.k_ikms[key] if k_emu is None else k_emu
            slices[key] = []
            for iz, z in enumerate(np.atleast_1d(zs)):
                iu = int(np.searchsorted(z_union, z))
                k_row = np.asarray(k_list[iz], dtype=float).reshape(-1)
                fingerprint = k_row.tobytes()
                if fingerprint in seen[iu]:
                    slices[key].append(seen[iu][fingerprint])
                    continue
                rows[iu].append(k_row)
                seen[iu][fingerprint] = (iu, lengths[iu], lengths[iu] + len(k_row))
                slices[key].append(seen[iu][fingerprint])
                lengths[iu] += len(k_row)
        k_union = [np.concatenate(row) for row in rows]
        self._union_grid = (z_union, k_union, slices)
        return self._union_grid

    def _emulator_p1d_per_dataset(self, like_params):
        """Evaluate the emulator once on the union grid and split it.

        Call after :meth:`_emulator_inputs_per_dataset` for the same columns.

        Parameters
        ----------
        like_params : mapping
            Columns of shape ``(n_batch,)``.

        Returns
        -------
        dict
            ``{key: (p1d, moments)}``: the emulator P1D (``Mpc``) as an
            ``(n_batch, n_z, n_k)`` array (zero padded) and the Kaiser metal
            moments in the same layout or ``None``; the ``emulator_P1D_Mpc``
            argument of :meth:`Theory.get_p1d_kms`.
        """
        z_union, k_union, slices = self._union_emulator_grid()
        dkms_diMpc = np.atleast_2d(self._union_dkms_diMpc)
        n_batch = dkms_diMpc.shape[0]
        emu_call = {name: np.broadcast_to(values, dkms_diMpc.shape)
                    for name, values in self._union_emulator_call.items()}
        n_k = max(len(k_row) for k_row in k_union)
        kin = np.zeros((n_batch, len(z_union), n_k))
        for iu, k_row in enumerate(k_union):
            kin[:, iu, :len(k_row)] = k_row[None, :] * dkms_diMpc[:, iu, None]
        p1d, moments = self.theory.emulate_p1d_Mpc_rows(z_union, kin, emu_call, like_params)

        def split(values, items):
            n_k_key = max(b - a for _, a, b in items)
            array = np.zeros((n_batch, len(items), n_k_key))
            for iz, (iu, a, b) in enumerate(items):
                array[:, iz, :b - a] = values[:, iu, a:b]
            return array

        out = {}
        for key, items in slices.items():
            key_moments = None
            if moments is not None:
                key_moments = {name: split(values, items) for name, values in moments.items()}
            out[key] = (split(p1d, items), key_moments)
        return out

    def predict_batch(self, columns, remove=None, apply_hull=True, return_emu_params=False):
        """Rebinned model P1D of every data set for a batch of points.

        The single forward model of the likelihood: cosmology and IGM
        (emulator inputs) once for all data sets, star priors and training
        hull before the emulator, one emulator call on the union of the data
        grids, then the observation model per group of data sets and the
        rebinning. One point is a batch of one.

        Parameters
        ----------
        columns : mapping of str to ndarray
            Physical parameter columns of shape ``(n_batch,)``.
        remove : mapping, optional
            Contaminant switches (figures).
        apply_hull : bool, default=True
            Apply the training-hull check (the star priors always apply).
        return_emu_params : bool, default=False
            Also return the emulator inputs of each data set.

        Returns
        -------
        predictions : dict
            ``{key: [ndarray (n_valid, n_k_data) per redshift]}`` for the
            accepted points.
        valid : ndarray of bool, shape (n_batch,)
            Points accepted by the star priors and the training hull.
        blobs : ndarray, shape (n_batch, n_blob)
            Blobs of every point.
        emu_params : dict, optional
            ``{key: emulator inputs (n_valid, n_z)}`` when requested.
        """
        emulator_inputs = self._emulator_inputs_per_dataset(columns)
        blobs = np.asarray(next(iter(emulator_inputs.values()))[2])
        valid = self._admissible_rows(columns, emulator_inputs, apply_hull=apply_hull)
        predictions, emu_params = {}, {}
        if not np.any(valid):
            return (predictions, valid, blobs, emu_params) if return_emu_params else (predictions, valid, blobs)
        if not np.all(valid):
            columns = {name: values[valid] for name, values in columns.items()}
            emulator_inputs = self._emulator_inputs_per_dataset(columns)
        emulator_p1d = self._emulator_p1d_per_dataset(columns)
        if self.marg_names and not all(name in columns for name in self.marg_names):
            # analytically marginalized coefficients not given: the model at
            # their conditional best fit (posterior mean) for every point
            base, templates = self._marg_templates(columns, emulator_inputs, emulator_p1d, remove)
            best = self._marg_solve(base, templates)[2]
            predictions = self._marg_combine(base, templates, best)
        else:
            predictions = self._observe(columns, emulator_inputs, emulator_p1d, remove)
        emu_params = {key: emulator_inputs[key][0] for key in predictions}
        if return_emu_params:
            return predictions, valid, blobs, emu_params
        return predictions, valid, blobs

    def _observe(self, columns, emulator_inputs, emulator_p1d, remove=None):
        """Observation model and rebinning of every data set from emulator output.

        Parameters
        ----------
        columns : mapping
            Physical parameter columns of the valid points, ``(n,)`` each.
        emulator_inputs, emulator_p1d : dict
            Outputs of :meth:`_emulator_inputs_per_dataset` and
            :meth:`_emulator_p1d_per_dataset` for ``columns``.
        remove : mapping, optional
            Contaminant switches (figures).

        Returns
        -------
        dict
            ``{key: [ndarray (n, n_k_data) per redshift]}``.
        """
        predictions = {}
        for keys in self.Rebin_data.groups:
            # data sets of a group share redshifts and the fine grid: one
            # contaminated P1D, then each data set's resolution correction
            lead = keys[0]
            fine = self.theory.get_p1d_kms(
                self.Rebin_data.zs[lead],
                self.Rebin_data.k_ikms[lead],
                self._group_params(keys, columns),
                k_ikms_emu=self.Rebin_data.k_ikms_emu[lead],
                remove=remove,
                emulator_inputs=emulator_inputs[lead],
                emulator_P1D_Mpc=emulator_p1d[lead],
            )
            for key in keys:
                own = self._dataset_fine_p1d(keys, key, fine, columns)
                predictions[key] = self.Rebin_data.rebinning(key, own)
        return predictions

    # ----- analytic marginalization of linear coefficients ---------------------

    def set_analytic_marg(self, prior_sigma=None):
        """Marginalize linear contaminant coefficients analytically.

        Parameters
        ----------
        prior_sigma : mapping, optional
            Coefficient family (e.g. ``"HCD_damp1"``) to the width of its
            zero-mean Gaussian prior (YAML ``analytic_marg``). Every free
            coefficient of a listed family leaves ``free_params``.

        Raises
        ------
        ValueError
            For a family that is not free, does not enter linearly
            (``otype`` must be ``const``) or has a non-positive width.

        Notes
        -----
        The observed P1D is affine in such coefficients ``a``: ``P = b + T a``,
        with templates ``T`` computed exactly by evaluating the observation
        model at ``a = 0`` and at unit vectors (one emulator call). With a
        prior ``N(0, S)``, ``F = T' C^-1 T + S^-1`` and ``g = T' C^-1 (d - b)``,
        the marginal log likelihood is ``log L(b) + g' F^-1 g / 2 - ln det F / 2``
        up to a constant. The ``ln det F`` term is required because ``T``
        depends on the other parameters. The coefficients are not bounded
        (they may become negative).
        """
        self.marg_names, self.marg_params = [], {}
        self.marg_sigma = np.zeros(0)
        prior_sigma = dict(prior_sigma or {})
        if not prior_sigma:
            return
        names, sigmas = [], []
        for family, sigma in sorted(prior_sigma.items()):
            sigma = float(sigma)
            members = [name for name in self.free_params if name.rsplit("_", 1)[0] == family]
            if not members:
                raise ValueError(f"analytic_marg: {family} has no free coefficients")
            if sigma <= 0:
                raise ValueError(f"analytic_marg: the prior width of {family} must be positive")
            otype = self._coefficient_otype(family)
            if otype != "const":
                raise ValueError(
                    f"analytic_marg: {family} enters the model through otype {otype!r}; "
                    f"set {family}_otype: const so that it is linear")
            names += members
            sigmas += [sigma] * len(members)
        self.marg_names = names
        self.marg_sigma = np.asarray(sigmas)
        self.marg_params = {name: self.free_params.pop(name) for name in names}
        self.free_param_names = list(self.free_params)
        if self.verbose and self.rank == 0:
            print(f"analytic marginalization over {len(names)} coefficients: {', '.join(names)}")

    def _coefficient_otype(self, family):
        """``otype`` of a contaminant or systematics coefficient family."""
        models = [self.theory.model_cont.hcd_model, self.theory.model_syst,
                  getattr(self.theory.model_syst, "resolution_model", None)]
        models += list(getattr(self.theory.model_cont, "metal_models", {}).values())
        for model in models:
            prop = getattr(model, "prop_coeffs", None) or {}
            if family + "_otype" in prop:
                return prop[family + "_otype"]
        raise ValueError(f"analytic_marg: no contaminant model has the family {family}")

    def _marg_templates(self, columns, emulator_inputs, emulator_p1d, remove=None):
        """Model at zero marginalized coefficients and its linear templates.

        Returns
        -------
        base : dict
            ``{key: [ndarray (n, n_k) per redshift]}`` at ``a = 0``.
        templates : dict
            ``{key: [ndarray (n, n_marg, n_k) per redshift]}``, ``dP/da``.
        """
        n = next(iter(emulator_p1d.values()))[0].shape[0]
        m = len(self.marg_names)
        # one observation-model call on (1 + m) stacked copies of the batch:
        # block 0 at a = 0, block j + 1 at a = unit vector j
        stacked = {name: np.tile(np.asarray(values, dtype=float), m + 1)
                   for name, values in columns.items() if name not in self.marg_names}
        for j, name in enumerate(self.marg_names):
            values = np.zeros((m + 1, n))
            values[j + 1] = 1.0
            stacked[name] = values.reshape(-1)
        rows_all = self._observe(stacked, _tile_rows(emulator_inputs, m + 1, n),
                                 _tile_rows(emulator_p1d, m + 1, n), remove)
        base, templates = {}, {}
        for key, rows in rows_all.items():
            blocks = [row.reshape(m + 1, n, row.shape[-1]) for row in rows]
            base[key] = [block[0] for block in blocks]
            templates[key] = [np.swapaxes(block[1:] - block[0][None], 0, 1) for block in blocks]
        return base, templates

    def _marg_weights(self, key, zmask=None):
        """Inverse covariance of the concatenated data vector of ``key``."""
        from scipy.linalg import block_diag

        if getattr(self, "joint_keys", None) and key in self.joint_keys and zmask is None:
            raise NotImplementedError(
                "analytic_marg with several correlated data sets (emulator or extra_cov_file)")

        data = self.data[key]
        full = self.full_icov_P1D_kms.get(key)
        if full is not None and zmask is None:
            return full
        blocks = []
        for iz, redshift in enumerate(data.z):
            block = np.asarray(self.icov_P1D_kms[key][iz])
            if zmask is not None and not np.any(np.abs(zmask - redshift) < 1.0e-3):
                block = np.zeros_like(block)
            blocks.append(block)
        return block_diag(*blocks)

    def _marg_solve(self, base, templates, zmask=None):
        """Fisher matrix, projection and conditional best fit of the coefficients.

        Returns
        -------
        F : ndarray, shape (n, n_marg, n_marg)
        g : ndarray, shape (n, n_marg)
        best : ndarray, shape (n, n_marg)
            Conditional posterior mean ``F^-1 g``.
        cov : ndarray, shape (n, n_marg, n_marg)
            Conditional posterior covariance ``F^-1``.
        """
        n = len(next(iter(base.values()))[0])
        m = len(self.marg_names)
        F = np.broadcast_to(np.diag(1.0 / self.marg_sigma**2), (n, m, m)).copy()
        g = np.zeros((n, m))
        for key in self.Rebin_data.zs:
            weights = self._marg_weights(key, zmask)
            data = np.concatenate([np.asarray(row) for row in self.data[key].P1D_kms])
            residual = data[None, :] - np.concatenate(base[key], axis=1)
            T = np.concatenate(templates[key], axis=2)
            TW = T @ weights
            F += TW @ np.swapaxes(T, 1, 2)
            g += np.einsum("nmk,nk->nm", TW, residual)
        cov = np.linalg.inv(F)
        best = np.einsum("nij,nj->ni", cov, g)
        return F, g, best, cov

    def _marg_combine(self, base, templates, coefficients):
        """Predictions ``b + T a`` for coefficient rows ``(n, n_marg)``."""
        return {key: [row + np.einsum("nmk,nm->nk", templates[key][iz], coefficients)
                      for iz, row in enumerate(rows)]
                for key, rows in base.items()}

    def _marg_log_like(self, base, templates, zmask=None, ignore_log_det_cov=None):
        """Marginal log likelihood and conditional best fit of a batch.

        Returns
        -------
        log_like : ndarray, shape (n,)
        best : ndarray, shape (n, n_marg)
        predictions : dict
            Model at ``best``.
        """
        F, g, best, cov = self._marg_solve(base, templates, zmask)
        log_like, _ = self.log_like_rows(base, zmask=zmask, ignore_log_det_cov=ignore_log_det_cov)
        _, logdet = np.linalg.slogdet(F)
        log_like = log_like + 0.5 * np.einsum("ni,ni->n", g, best) - 0.5 * logdet
        return log_like, best, self._marg_combine(base, templates, best)

    def marginalized_coefficients(self, parameters):
        """Conditional posterior of the marginalized coefficients at one point.

        Parameters
        ----------
        parameters : mapping
            Physical values of the free parameters.

        Returns
        -------
        dict or None
            ``names``, ``mean`` and ``cov`` of the coefficients given the other
            parameters, and ``F`` and ``g``; ``None`` for a rejected point or
            without analytic marginalization.
        """
        if not self.marg_names:
            return None
        like_params = parameter_space.values_from_point(self.free_params, parameters)
        columns = {name: np.array([value], dtype=float) for name, value in like_params.items()}
        base, templates, valid, _ = self._predict_marg(columns)
        if not valid[0]:
            return None
        F, g, best, cov = self._marg_solve(base, templates)
        return dict(names=list(self.marg_names), mean=best[0], cov=cov[0], F=F[0], g=g[0])

    def _predict_marg(self, columns, apply_hull=True):
        """Base predictions and templates of a batch (see :meth:`predict_batch`)."""
        emulator_inputs = self._emulator_inputs_per_dataset(columns)
        blobs = np.asarray(next(iter(emulator_inputs.values()))[2])
        valid = self._admissible_rows(columns, emulator_inputs, apply_hull=apply_hull)
        if not np.any(valid):
            return {}, {}, valid, blobs
        if not np.all(valid):
            columns = {name: values[valid] for name, values in columns.items()}
            emulator_inputs = self._emulator_inputs_per_dataset(columns)
        emulator_p1d = self._emulator_p1d_per_dataset(columns)
        base, templates = self._marg_templates(columns, emulator_inputs, emulator_p1d)
        return base, templates, valid, blobs

    def _log_like_batch(self, columns, zmask=None, ignore_log_det_cov=None, per_redshift=False,
                        profile=False):
        """Log likelihood of a batch, marginalizing analytically if configured.

        Parameters
        ----------
        profile : bool, default=False
            With analytic marginalization, return the plain Gaussian log
            likelihood at the conditional best fit of the coefficients
            (``-chi2/2``) instead of the marginal likelihood.

        Returns
        -------
        log_like : ndarray, shape (n_valid,)
        per_z : dict
        valid : ndarray of bool, shape (n,)
        blobs : ndarray, shape (n, n_blob)
        """
        if not self.marg_names:
            predictions, valid, blobs = self.predict_batch(columns)
            if not np.any(valid):
                return np.zeros(0), {}, valid, blobs
            log_like, per_z = self.log_like_rows(
                predictions, zmask=zmask, ignore_log_det_cov=ignore_log_det_cov,
                per_redshift=per_redshift)
            return log_like, per_z, valid, blobs
        base, templates, valid, blobs = self._predict_marg(columns)
        if not np.any(valid):
            return np.zeros(0), {}, valid, blobs
        log_like, _, predictions = self._marg_log_like(
            base, templates, zmask=zmask, ignore_log_det_cov=ignore_log_det_cov)
        profile_like, per_z = self.log_like_rows(
            predictions, zmask=zmask, ignore_log_det_cov=ignore_log_det_cov,
            per_redshift=per_redshift)
        return (profile_like if profile else log_like), per_z, valid, blobs

    def get_p1d_kms(
        self,
        parameters=None,
        return_covar=False,
        return_blob=False,
        return_emu_params=False,
        apply_hull=True,
        remove=None,
    ):
        """Rebinned model P1D of every data set at one point.

        Parameters
        ----------
        parameters : mapping, optional
            Full or partial named physical point; omitted values use defaults.
        return_covar, return_blob, return_emu_params : bool, default=False
            Request the corresponding extras (historical API: they are
            returned only with ``return_blob`` or ``return_emu_params``).
        apply_hull : bool, default=True
            Apply the training-hull check.
        remove : mapping, optional
            Contaminant switches (figures).

        Returns
        -------
        tuple or None
            ``(predictions, extras)``: P1D per data set and redshift, and per
            data set the list ``[covariances], [blob], [emulator inputs]`` as
            requested; ``None`` for a point rejected by the star priors or the
            training hull. See :meth:`predict_batch` (one point is a batch of
            one).
        """
        # omitted values (or the whole point) take the fiducial values of the free parameters:
        # predict_batch needs one column per free parameter to form a batch of one
        point = dict(self.free_params)
        point.update(parameters or {})
        like_params = parameter_space.values_from_point(self.free_params, point)
        columns = {name: np.array([value], dtype=float) for name, value in like_params.items()}
        predictions, valid, blobs, emu_params = self.predict_batch(
            columns, remove=remove, apply_hull=apply_hull, return_emu_params=True)
        if not valid[0]:
            return None
        blob = tuple(blobs[0])
        all_p1ds, other_stuff = {}, {}
        for key, rows in predictions.items():
            all_p1ds[key] = [values[0] for values in rows]
            extras = []
            if return_blob or return_emu_params:
                if return_covar:
                    extras.append([])
                if return_blob:
                    extras.append(blob)
                if return_emu_params:
                    extras.append({name: values[0] for name, values in emu_params[key].items()})
            other_stuff[key] = extras
        return all_p1ds, other_stuff

    def get_chi2(self, parameters=None, return_all=False, zmask=None):
        """Compute chi2 using data and theory (data plus emulator covariance).

        Parameters
        ----------
        parameters : mapping, optional
            Physical free-parameter values.
        return_all : bool, default=False
            Also return per-data-set, per-redshift chi-squared arrays.
        zmask : float or array-like, optional
            Exactly one diagnostic redshift, or ``None`` for a joint fit.

        Returns
        -------
        float or tuple
            Total chi-squared, optionally with per-redshift contributions.

        Notes
        -----
        ``zmask`` is a diagnostic single-redshift fit only. It intentionally
        uses that redshift's covariance block and cannot retain cross-redshift
        covariance terms. Use ``zmask=None`` for a joint fit.
        """

        # with analytic marginalization: the chi2 of the conditional best fit
        log_like, log_like_all = self.get_log_like(
            parameters, ignore_log_det_cov=True, zmask=zmask, profile=True
        )

        # rejected prediction (out of bounds or non-finite model)
        if not isinstance(log_like_all, dict):
            if return_all:
                return np.inf, {}
            return np.inf

        chi2_eachz = {}
        for key in log_like_all:
            chi2_eachz[key] = -2.0 * log_like_all[key]

        chi2_total = -2.0 * log_like

        if return_all:
            return chi2_total, chi2_eachz
        else:
            return chi2_total

    def log_like_rows(self, predictions, zmask=None, ignore_log_det_cov=None, per_redshift=False):
        """Gaussian log likelihood of a batch of predictions.

        Parameters
        ----------
        predictions : dict
            ``{key: [ndarray (n, n_k_data) per redshift]}`` (:meth:`predict_batch`).
        zmask : float, optional
            One diagnostic redshift (its covariance block only).
        ignore_log_det_cov : bool, optional
            Omit the covariance normalization; default: not
            ``include_logdet`` of the configuration (omitted).
        per_redshift : bool, default=False
            Also return the per-redshift contributions (from the redshift
            blocks of the covariance, also when the full covariance is used
            for the total).

        Returns
        -------
        log_like : ndarray, shape (n,)
        per_z : dict
            ``{key: ndarray (n, n_z)}`` with ``per_redshift`` (else empty).
        """
        if ignore_log_det_cov is None:
            ignore_log_det_cov = not self.include_logdet
        n = len(next(iter(predictions.values()))[0])
        log_like = np.zeros(n)
        per_z = {}
        joint_keys = getattr(self, "joint_keys", None) if zmask is None else None
        if joint_keys:
            # correlated data sets (emulator, extra_cov_file): one joint chi2
            residual = np.concatenate([
                self.data[key].full_P1D_kms[None, :] - np.concatenate(predictions[key], axis=1)
                for key in joint_keys], axis=1)
            log_like -= 0.5 * self._chi2_rows(
                residual, self.joint_icov_P1D_kms, self.joint_chol_P1D_kms, ignore_log_det_cov)
        for key in self.Rebin_data.zs:
            data = self.data[key]
            full_icov = self.full_icov_P1D_kms.get(key)
            use_full = full_icov is not None and zmask is None
            if joint_keys and key in joint_keys:
                if per_redshift:
                    per_z[key] = np.stack([
                        -0.5 * self._chi2_rows(
                            np.asarray(data.P1D_kms[iz])[None, :] - predictions[key][iz],
                            self.icov_P1D_kms[key][iz], self.chol_P1D_kms[key][iz], ignore_log_det_cov)
                        for iz in range(len(data.z))], axis=1)
                continue
            if per_redshift or not use_full:
                blocks = np.zeros((n, len(data.z)))
                for iz, redshift in enumerate(data.z):
                    if zmask is not None and not np.any(np.abs(zmask - redshift) < 1.0e-3):
                        continue
                    residual = np.asarray(data.P1D_kms[iz])[None, :] - predictions[key][iz]
                    blocks[:, iz] = -0.5 * self._chi2_rows(
                        residual, self.icov_P1D_kms[key][iz], self.chol_P1D_kms[key][iz],
                        ignore_log_det_cov)
                if per_redshift:
                    per_z[key] = blocks
                if not use_full:
                    log_like += blocks.sum(axis=1)
            if use_full:
                residual = data.full_P1D_kms[None, :] - np.concatenate(predictions[key], axis=1)
                log_like -= 0.5 * self._chi2_rows(
                    residual, full_icov, self.full_chol_P1D_kms.get(key), ignore_log_det_cov)
        return log_like, per_z

    def whitening_blocks(self):
        """Residual blocks of the chi2 and their whitening matrices, for least squares.

        Mirrors :meth:`log_like_rows` for a joint fit (no ``zmask``): one block for the
        correlated data sets (``joint_keys``), then each other data set with its full
        covariance, or redshift by redshift. ``W`` satisfies ``W.T @ W = C^-1``, so the chi2
        of a block is ``|W @ (data - model)|^2``.

        Returns
        -------
        list of tuple
            ``(tag, W, data)`` with ``tag`` ``("joint", keys)``, ``("full", key)`` or
            ``("z", key, iz)``.
        """
        from scipy.linalg import cholesky

        def whiten(icov):
            return cholesky(np.asarray(icov, dtype=float), lower=True).T

        blocks = []
        joint = getattr(self, "joint_keys", None) or []
        if joint:
            data = np.concatenate([self.data[key].full_P1D_kms for key in joint])
            blocks.append((("joint", tuple(joint)), whiten(self.joint_icov_P1D_kms), data))
        for key in self.Rebin_data.zs:
            if key in joint:
                continue
            full = self.full_icov_P1D_kms.get(key)
            if full is not None:
                blocks.append((("full", key), whiten(full), self.data[key].full_P1D_kms))
            else:
                for iz in range(len(self.data[key].z)):
                    blocks.append((("z", key, iz), whiten(self.icov_P1D_kms[key][iz]),
                                   np.asarray(self.data[key].P1D_kms[iz])))
        return blocks

    def whitened_residuals(self, parameters, blocks, apply_hull=True):
        """Whitened residuals of the data and of the Gaussian priors at one point.

        ``sum(residuals**2)`` is ``-2 ln`` posterior up to a constant (``chi2`` plus the
        Gaussian priors), the objective of the Nelder--Mead minimizer.

        Parameters
        ----------
        parameters : mapping
            Physical free-parameter values.
        blocks : list
            Output of :meth:`whitening_blocks`.
        apply_hull : bool, default=True
            Reject points outside the emulator training hull.

        Returns
        -------
        ndarray or None
            ``None`` for a point rejected by the bounds, the star priors or the training hull.
        """
        if not self.parameters_in_bounds(parameter_space.values_from_point(self.free_params, parameters)):
            return None
        out = self.get_p1d_kms(parameters, apply_hull=apply_hull)
        if out is None:
            return None
        model = out[0] if isinstance(out, tuple) else out
        res = []
        for tag, w, data in blocks:
            if tag[0] == "joint":
                pred = np.concatenate([np.concatenate(model[key]) for key in tag[1]])
            elif tag[0] == "full":
                pred = np.concatenate(model[tag[1]])
            else:
                pred = np.asarray(model[tag[1]][tag[2]])
            res.append(w @ (data - pred))
        if self.Gauss_priors is not None:
            values = np.asarray([parameters[name] for name in self.free_params], dtype=float)
            sigma = np.asarray(self.Gauss_priors, dtype=float)
            ok = np.isfinite(sigma) & (sigma > 0)
            res.append((values[ok] - np.asarray(self.Gauss_priors_mean, dtype=float)[ok]) / sigma[ok])
        res = np.concatenate(res)
        return res if np.all(np.isfinite(res)) else None

    def _chi2_rows(self, residual, icov, chol, ignore_log_det_cov=True):
        """``r C^-1 r`` (plus ``ln det C`` unless ignored) of residual rows ``(n, m)``."""
        # extreme emulator outputs (e.g. near prior edges) can overflow; the
        # resulting inf/nan rejects the point
        with numpy_errors_once("likelihood chi2"):
            if self.covariance_method == "cholesky":
                chi2 = np.sum(residual * cho_solve(chol, residual.T, check_finite=False).T, axis=1)
            else:
                chi2 = np.sum((residual @ icov) * residual, axis=1)
        if not ignore_log_det_cov:
            chi2 = chi2 + _log_det_cov(icov, chol, self.covariance_method)
        return chi2

    def get_log_like(
        self,
        parameters=None,
        ignore_log_det_cov=None,
        return_blob=False,
        zmask=None,
        profile=False,
    ):
        """Gaussian log likelihood of one point and its per-redshift contributions.

        With analytic marginalization (YAML ``analytic_marg``) this is the
        marginal likelihood, unless ``profile`` asks for the plain Gaussian
        log likelihood at the conditional best fit of the marginalized
        coefficients; the per-redshift contributions are always the latter.

        Parameters
        ----------
        parameters : mapping, optional
            Physical free-parameter values.
        ignore_log_det_cov : bool, optional
            Omit covariance normalization determinants; default: not
            ``include_logdet`` of the configuration (omitted).
        return_blob : bool, default=False
            Include the blob of the point.
        zmask : float or array-like, optional
            Exactly one diagnostic redshift, or ``None`` for the joint fit.

        Returns
        -------
        list
            ``[log_like, log_like_all]`` and, when requested,
            ``[log_like, log_like_all, blob]``. Rejected or non-finite
            predictions return negative infinities (and a zero blob).

        A non-null ``zmask`` may select exactly one redshift. This is for
        one-redshift diagnostic fits: selecting a subset omits cross-redshift
        covariance, so multi-redshift masks are rejected.
        """
        zmask = self._validate_single_redshift_mask(zmask)
        null_out = [-np.inf, -np.inf]
        if return_blob:
            null_out.append(tuple([0] * len(self.theory.blob_names)))
        like_params = (
            {} if parameters is None
            else parameter_space.values_from_point(self.free_params, parameters)
        )
        columns = {name: np.array([value], dtype=float) for name, value in like_params.items()}
        log_like, per_z, valid, blobs = self._log_like_batch(
            columns, zmask=zmask, ignore_log_det_cov=ignore_log_det_cov, per_redshift=True,
            profile=profile)
        if not valid[0]:
            return null_out
        log_like = log_like[0]
        # something went wrong (nan, or +inf from overflow)
        if not np.isfinite(log_like):
            return null_out
        out = [log_like, {key: values[0] for key, values in per_z.items()}]
        if return_blob:
            out.append(tuple(blobs[0]))
        return out

    @staticmethod
    def _validate_single_redshift_mask(zmask):
        """Normalize a diagnostic redshift mask and reject unsafe subsets.

        Parameters
        ----------
        zmask : float or array-like, optional
            One finite redshift, or ``None`` for a full joint fit.

        Returns
        -------
        ndarray or None
            One-element floating-point array or ``None``.

        Raises
        ------
        ValueError
            If more than one redshift, a non-vector value, or a non-finite
            redshift is supplied.
        """

        if zmask is None:
            return None
        zmask = np.asarray(zmask, dtype=float)
        if zmask.ndim == 0:
            zmask = zmask.reshape(1)
        elif zmask.ndim != 1:
            raise ValueError("zmask must be one redshift value or None")
        if zmask.size != 1:
            raise ValueError(
                "zmask supports exactly one redshift. A multi-redshift subset "
                "would drop retained cross-redshift covariance; use zmask=None "
                "for a joint fit."
            )
        if not np.isfinite(zmask[0]):
            raise ValueError("zmask must contain one finite redshift")
        return zmask

    def regulate_log_like(self, log_like):
        """Replace invalid or excessively small likelihood values with a floor.

        Parameters
        ----------
        log_like : float or None
            Candidate log likelihood.

        Returns
        -------
        float
            ``min_log_like`` for ``None``/NaN values, otherwise the maximum
            of the candidate and ``min_log_like``.
        """

        if (log_like is None) or math.isnan(log_like):
            return self.min_log_like

        return max(self.min_log_like, log_like)

    def parameters_in_bounds(self, parameters):
        """Return whether named physical values satisfy uniform prior bounds.

        Parameters
        ----------
        parameters : mapping
            Full or partial named physical parameter values.

        Returns
        -------
        bool
            True only when every free parameter lies within its inclusive
            configured physical interval.
        """

        parameters = parameter_space.values_from_point(self.free_params, parameters)
        return all(
            parameter["min_value"] <= parameters[name] <= parameter["max_value"]
            for name, parameter in self.free_params.items()
        )

    def get_log_prior(self, parameters):
        """Compute uniform-bound and optional Gaussian log prior.

        Parameters
        ----------
        parameters : mapping
            Full or partial named physical parameter values.

        Returns
        -------
        float
            ``min_log_like`` outside uniform bounds, zero with no active
            Gaussian priors, or the summed Gaussian log prior.
        """

        parameters = parameter_space.values_from_point(self.free_params, parameters)
        if not self.parameters_in_bounds(parameters):
            return self.min_log_like
        if self.Gauss_priors is None:
            return 0.0
        values = np.asarray([parameters[name] for name in self.free_params])
        return -np.sum(
            (self.Gauss_priors_mean - values) ** 2 / (2 * self.Gauss_priors**2)
        )

    def compute_log_prob(
        self, parameters, return_blob=False, ignore_log_det_cov=None, zmask=None
    ):
        """Compute posterior from physical values, likelihood, and priors.

        Parameters
        ----------
        parameters : mapping
            Full or partial named physical parameter values.
        return_blob : bool, default=False
            Return the theory blob with the posterior.
        ignore_log_det_cov : bool, optional
            Forward covariance-normalization choice to likelihood evaluation
            (default: not ``include_logdet``).
        zmask : float or array-like, optional
            One diagnostic redshift or ``None``.

        Returns
        -------
        float or tuple
            Posterior log probability, optionally paired with theory blob.
        """

        parameters = parameter_space.values_from_point(self.free_params, parameters)
        if not self.parameters_in_bounds(parameters):
            if return_blob:
                return self.min_log_like, self.theory.get_blob()
            return self.min_log_like

        log_prior = self.get_log_prior(parameters)
        if return_blob:
            log_like, _, blob = self.get_log_like(
                parameters,
                ignore_log_det_cov=ignore_log_det_cov,
                return_blob=True,
                zmask=zmask,
            )
        else:
            log_like, _ = self.get_log_like(
                parameters,
                ignore_log_det_cov=ignore_log_det_cov,
                return_blob=False,
                zmask=zmask,
            )
        log_like = self.regulate_log_like(log_like)
        if return_blob:
            return log_like + log_prior, blob
        return log_like + log_prior

    def log_prob(self, parameters, ignore_log_det_cov=None, zmask=None):
        """Return posterior log probability for physical parameter values.

        Parameters
        ----------
        parameters : mapping
            Full or partial named physical parameter values.
        ignore_log_det_cov : bool, optional
            Omit covariance normalization determinants; default: not
            ``include_logdet`` of the configuration (omitted).
        zmask : float or array-like, optional
            One diagnostic redshift or ``None``.

        Returns
        -------
        float
            Posterior log probability.
        """

        return self.compute_log_prob(
            parameters,
            return_blob=False,
            ignore_log_det_cov=ignore_log_det_cov,
            zmask=zmask,
        )

    def log_prob_and_blobs(
        self, parameters, ignore_log_det_cov=None, zmask=None
    ):
        """Return posterior log probability and flattened theory blobs.

        Parameters
        ----------
        parameters : mapping
            Full or partial named physical parameter values.
        ignore_log_det_cov : bool, optional
            Omit covariance normalization determinants; default: not
            ``include_logdet`` of the configuration (omitted).
        zmask : float or array-like, optional
            One diagnostic redshift or ``None``.

        Returns
        -------
        tuple
            Posterior log probability followed by theory blob values.
        """

        lnprob, blob = self.compute_log_prob(
            parameters,
            return_blob=True,
            ignore_log_det_cov=ignore_log_det_cov,
            zmask=zmask,
        )
        return lnprob, *blob

    def _parameter_columns(self, parameters_batch):
        """Physical parameter columns of every free parameter.

        Parameters
        ----------
        parameters_batch : mapping or iterable of mapping
            Columns of shape ``(n_batch,)``, or one mapping per point.

        Returns
        -------
        dict of str to ndarray
            ``(n_batch,)`` per free parameter (absent ones at their value).

        Raises
        ------
        ValueError
            If a column is not one-dimensional or columns differ in length.
        """
        if not isinstance(parameters_batch, dict):
            points = [parameter_space.values_from_point(self.free_params, point)
                      for point in parameters_batch]
            parameters_batch = {name: np.array([point[name] for point in points], dtype=float)
                                for name in self.free_params}
        columns, n_batch, scalar = as_columns(parameters_batch)
        if scalar and parameters_batch:
            raise ValueError("batched parameters must have shape (n_batch,)")
        return {
            name: columns[name] if name in columns else np.full(n_batch, parameter["value"], dtype=float)
            for name, parameter in self.free_params.items()
        } | {name: values for name, values in columns.items() if name not in self.free_params}

    def _admissible_rows(self, columns, emulator_inputs, apply_hull=True):
        """Input, star-prior and training-hull check of every row of a batch.

        Parameters
        ----------
        columns : mapping
            Physical parameter columns of shape ``(n_batch,)``.
        emulator_inputs : dict
            Output of :meth:`_emulator_inputs_per_dataset` for ``columns``.
        apply_hull : bool, default=True
            Apply the training-hull check.

        Returns
        -------
        ndarray of bool
            ``True`` for rows that :meth:`Theory.is_admissible` accepts.
        """
        n_batch = len(next(iter(columns.values()))) if columns else 1
        union_call = self._union_emulator_call
        if self.theory.star_priors is None and not (self.theory.use_hull and apply_hull):
            # physical inputs only (Theory.is_admissible), for all rows at once
            ok = admissible_inputs({name: np.atleast_2d(values) for name, values in union_call.items()})
            return np.broadcast_to(ok, (n_batch,)).copy()
        z_union = self._union_emulator_grid()[0]
        blobs = next(iter(emulator_inputs.values()))[2]
        return np.asarray([
            self.theory.is_admissible(
                z_union,
                {name: np.atleast_2d(values)[index] for name, values in union_call.items()},
                blobs[index],
                row(columns, index),
                apply_hull=apply_hull,
            )
            for index in range(n_batch)
        ])

    def log_prob_and_blobs_batch(
        self, parameters_batch, ignore_log_det_cov=None, zmask=None
    ):
        """Posterior and blobs of a batch of physical parameter points.

        Parameters
        ----------
        parameters_batch : mapping or iterable of mapping
            Columns of shape ``(n_batch,)``, or one mapping per point.
        ignore_log_det_cov : bool, optional
            Omit covariance normalization determinants; default: not
            ``include_logdet`` of the configuration (omitted).
        zmask : float or array-like, optional
            One diagnostic redshift or ``None`` for joint fitting.

        Returns
        -------
        list of tuple
            One tuple per point: the log posterior followed by the blob
            values. Points out of bounds, rejected by the star priors or the
            training hull, or with non-finite predictions get the posterior
            floor ``min_log_like``.
        """
        zmask = self._validate_single_redshift_mask(zmask)
        columns = self._parameter_columns(parameters_batch)
        names = list(self.free_params)
        values = np.stack([columns[name] for name in names], axis=1)
        low = np.array([self.free_params[name]["min_value"] for name in names])
        high = np.array([self.free_params[name]["max_value"] for name in names])
        in_bounds = np.all((values >= low) & (values <= high), axis=1)
        n_points = len(values)
        log_post = np.full(n_points, self.min_log_like, dtype=float)
        blobs = np.tile(np.asarray(self.theory.get_blob(), dtype=float), (n_points, 1))
        if np.any(in_bounds):
            inside = {name: column[in_bounds] for name, column in columns.items()}
            log_like, _, valid, inside_blobs = self._log_like_batch(
                inside, zmask=zmask, ignore_log_det_cov=ignore_log_det_cov)
            index = np.flatnonzero(in_bounds)
            blobs[index] = inside_blobs
            if np.any(valid):
                log_prior = 0.0
                if self.Gauss_priors is not None:
                    log_prior = -np.sum(
                        (self.Gauss_priors_mean - values[index[valid]]) ** 2
                        / (2 * self.Gauss_priors**2), axis=1)
                # fmax maps NaN (non-finite predictions) to the floor
                log_post[index[valid]] = np.fmax(log_like, self.min_log_like) + log_prior
        return [(log_post[i], *blobs[i]) for i in range(n_points)]

    def plot_p1d(self, values=None, **kwargs):
        """Model and data P1D (convenience for :func:`cup1d.postprocessing.p1d.plot_p1d`).

        Parameters
        ----------
        values : array-like or mapping, optional
            Sampling coordinates or physical parameter values.
        **kwargs
            Options of :func:`cup1d.postprocessing.p1d.plot_p1d`.

        Returns
        -------
        object
            What :func:`cup1d.postprocessing.p1d.plot_p1d` returns.
        """
        from cup1d.postprocessing.p1d import plot_p1d

        return plot_p1d(self, values, **kwargs)

    # def overplot_emulator_calls(
    #     self,
    #     param_1,
    #     param_2,
    #     values=None,
    #     tau_scalings=True,
    #     temp_scalings=True,
    # ):
    #     """For parameter pair (param1,param2), overplot emulator calls
    #     with values stored in archive, color coded by redshift"""

    #     # mask post-process scalings (optional)
    #     emu_data = self.theory.emulator.archive.data
    #     Nemu = len(emu_data)
    #     if not tau_scalings:
    #         mask_tau = [x["scale_tau"] == 1.0 for x in emu_data]
    #     else:
    #         mask_tau = [True] * Nemu
    #     if not temp_scalings:
    #         mask_temp = [
    #             (x["scale_T0"] == 1.0) & (x["scale_gamma"] == 1.0)
    #             for x in emu_data
    #         ]
    #     else:
    #         mask_temp = [True] * Nemu

    #     # figure out values of param_1,param_2 in archive
    #     emu_1 = np.array(
    #         [
    #             emu_data[i][param_1]
    #             for i in range(Nemu)
    #             if (mask_tau[i] & mask_temp[i])
    #         ]
    #     )
    #     emu_2 = np.array(
    #         [
    #             emu_data[i][param_2]
    #             for i in range(Nemu)
    #             if (mask_tau[i] & mask_temp[i])
    #         ]
    #     )

    #     # translate sampling point (in unit cube) to parameter values
    #     if values is not None:
    #         like_params = self.parameters_from_sampling_point(values)
    #     else:
    #         like_params = []
    #     emu_calls = self.theory.get_emulator_calls(like_params=like_params)
    #     # figure out values of param_1,param_2 called
    #     call_1 = [emu_call[param_1] for emu_call in emu_calls]
    #     call_2 = [emu_call[param_2] for emu_call in emu_calls]

    #     # overplot
    #     zs = self.data.z
    #     emu_z = np.array(
    #         [
    #             emu_data[i]["z"]
    #             for i in range(Nemu)
    #             if (mask_tau[i] & mask_temp[i])
    #         ]
    #     )
    #     zmin = min(min(emu_z), min(zs))
    #     zmax = max(max(emu_z), max(zs))
    #     plt.scatter(emu_1, emu_2, c=emu_z, s=1, vmin=zmin, vmax=zmax)
    #     plt.scatter(call_1, call_2, c=zs, s=50, vmin=zmin, vmax=zmax)
    #     cbar = plt.colorbar()
    #     cbar.set_label("Redshift", labelpad=+1)
    #     plt.xlabel(param_1)
    #     plt.ylabel(param_2)
    #     plt.show()

    #     return

    def set_ic_from_z_at_time(self, fname, verbose=True):
        """Initialize free coefficients from independent redshift-bin fits.

        Parameters
        ----------
        fname : path-like
            NumPy result dictionary from an at-a-time fit, with best-fit
            parameter values indexed by redshift.
        verbose : bool, default=True
            Print assigned physical values on the MPI root rank.

        Returns
        -------
        None
            Updates free-parameter values and resets IGM/HCD/metal model
            coefficients consistently.

        Raises
        ------
        ValueError
            If a free coefficient has no matching configured redshift node.
        """

        dir_out = np.load(fname, allow_pickle=True).item()

        # Update the physical fiducial values from the saved best fit.
        for name, parameter in self.free_params.items():
            if name in ["As", "ns"]:
                continue
            pname, iistr = split_string(name)
            ii = int(iistr)

            if pname in getattr(self.args, "arinyo_params", ()) and \
                    getattr(self.args, "emulator_label", None) == "arinyo_direct":
                # Arinyo coefficients (arinyo_direct): never in IC files, keep the training fiducial
                if verbose and (self.rank == 0):
                    print(f"{name}: Arinyo coefficient, keeping its fiducial value")
                continue
            if (pname + "_znodes") in self.args.fid_igm:
                znode = self.args.fid_igm[pname + "_znodes"][ii]
            elif (pname + "_znodes") in self.args.fid_cont:
                znode = self.args.fid_cont[pname + "_znodes"][ii]
            elif (pname + "_znodes") in self.args.fid_syst:
                znode = self.args.fid_syst[pname + "_znodes"][ii]
            else:
                raise ValueError("Could not find znode for " + name)

            iz = np.argmin(np.abs(dir_out["z"] - znode))
            # print(iz, znode, dir_out["z"][iz])
            # print(dir_out["pnames"][iz], pname + "_0")
            # convert from the otype the file was written with (files that
            # do not record it used the baseline otypes)
            saved_otype = dir_out.get("otypes", {}).get(pname + "_0") or legacy_otype(pname)
            parameter["value"] = convert_otype(
                _at_a_time_value(dir_out, iz, pname + "_0"),
                saved_otype,
                history_otype(self.args, pname),
                floor=parameter["min_value"],
                to_soft_floor=soft_floor(self.args.fid_cont, pname),
            )

            if verbose and (self.rank == 0):
                print(
                    name,
                    "\t",
                    np.round(parameter["value"], 3),
                    "\t",
                    np.round(parameter["min_value"], 3),
                    "\t",
                    np.round(parameter["max_value"], 3),
                    "\t",
                    parameter["Gauss_priors_width"],
                    parameter["fixed"],
                )

        # reset the coefficients of the models
        parameter_values = {
            name: parameter["value"]
            for name, parameter in self.free_params.items()
        }
        self.theory.model_igm.models["F_model"].reset_coeffs(
            parameter_values, rank=self.rank
        )
        self.theory.model_igm.models["T_model"].reset_coeffs(
            parameter_values, rank=self.rank
        )
        self.theory.model_cont.hcd_model.reset_coeffs(parameter_values, rank=self.rank)
        self.theory.model_cont.metal_models["Si_mult"].reset_coeffs(
            parameter_values, rank=self.rank
        )
        self.theory.model_cont.metal_models["Si_add"].reset_coeffs(
            parameter_values, rank=self.rank
        )

    def set_ic_global(self, fname, verbose=True):
        """Initialize free coefficients from a global redshift-dependent fit.

        Parameters
        ----------
        fname : path-like
            NumPy result dictionary containing fitted coefficient histories,
            and optionally scalar ``As`` and ``ns`` entries (``{'val': x}``).
        verbose : bool, default=True
            Print assigned physical values on the MPI root rank.

        Returns
        -------
        None
            Updates configured fixed flags, interpolates coefficient values at
            model nodes, resets contaminant/IGM coefficient models, and sets
            free ``As``/``ns`` when the file stores them (otherwise they keep
            their fiducial values). Coefficient families absent from the file
            (e.g. a metal model newer than it) also keep their fiducial values.

        Raises
        ------
        ValueError
            If a requested parameter has no matching model-node configuration.
        """
        dir_out = np.load(fname, allow_pickle=True).item()

        # Update the physical fiducial values from the saved best fit.
        for name, parameter in self.free_params.items():
            if name in ["As", "ns"]:
                # Older files do not store cosmology; keep the fiducial value.
                if name in dir_out:
                    parameter["value"] = float(dir_out[name]["val"])
                    if verbose and (self.rank == 0):
                        print(name, "\t", parameter["value"])
                continue
            pname, iistr = split_string(name)
            ii = int(iistr)

            if pname in getattr(self.args, "arinyo_params", ()) and \
                    getattr(self.args, "emulator_label", None) == "arinyo_direct":
                # Arinyo coefficients (arinyo_direct): never in IC files, keep the training fiducial
                if verbose and (self.rank == 0):
                    print(f"{name}: Arinyo coefficient, keeping its fiducial value")
                continue
            if (pname + "_znodes") in self.args.fid_igm:
                znode = self.args.fid_igm[pname + "_znodes"][ii]
                isfixed = self.args.fid_igm[pname + "_fixed"]
            elif (pname + "_znodes") in self.args.fid_cont:
                znode = self.args.fid_cont[pname + "_znodes"][ii]
                isfixed = self.args.fid_cont[pname + "_fixed"]
            elif (pname + "_znodes") in self.args.fid_syst:
                znode = self.args.fid_syst[pname + "_znodes"][ii]
                isfixed = self.args.fid_syst[pname + "_fixed"]
            else:
                raise ValueError(
                    pname + "_znodes not found in either fid_igm, fid_cont, or fid_syst"
                )

            parameter["fixed"] = isfixed

            if (pname not in dir_out) and (pname == "HCD_const"):
                parameter["value"] = 0
            elif pname == "kF_filt_kms" and pname not in dir_out and "kF_kms" in dir_out:
                # sampled filtering scale (forest_mpg7a), absent from older files: the factor of kF, so the two keep
                # the ratio of the reference simulation (they are tightly correlated: a start with kF moved and
                # kF_filt at its fiducial can fall outside the narrow kF-kF_filt training hull)
                parameter["value"] = interp_ic_history(
                    dir_out["kF_kms"], "kF_kms", znode, history_otype(self.args, pname),
                    floor=parameter["min_value"], to_soft_floor=soft_floor(self.args.fid_cont, pname),
                )
            elif pname not in dir_out:
                # e.g. a metal model newer than the file: keep the fiducial value
                if verbose and (self.rank == 0):
                    print(f"{name}: not in the IC file, keeping its fiducial value")
            else:
                # interpolated in the otype the file was written with, then
                # converted to the configured one
                parameter["value"] = interp_ic_history(
                    dir_out[pname],
                    pname,
                    znode,
                    history_otype(self.args, pname),
                    floor=parameter["min_value"],
                    to_soft_floor=soft_floor(self.args.fid_cont, pname),
                )

            if verbose and (self.rank == 0):
                print(
                    name,
                    "\t",
                    np.round(parameter["value"], 3),
                    "\t",
                    np.round(parameter["min_value"], 3),
                    "\t",
                    np.round(parameter["max_value"], 3),
                    "\t",
                    parameter["Gauss_priors_width"],
                    parameter["fixed"],
                )

        # reset the coefficients of the models
        parameter_values = {
            name: parameter["value"]
            for name, parameter in self.free_params.items()
        }
        # self.theory.model_igm.models["F_model"].reset_coeffs(
        #     free_params, rank=self.rank
        # )
        # self.theory.model_igm.models["T_model"].reset_coeffs(
        #     free_params, rank=self.rank
        # )
        for model in self.theory.model_igm.models:
            self.theory.model_igm.models[model].reset_coeffs(
                parameter_values, rank=self.rank
            )

        self.theory.model_cont.hcd_model.reset_coeffs(parameter_values, rank=self.rank)

        # self.theory.model_cont.metal_models["Si_mult"].reset_coeffs(
        #     free_params, rank=self.rank
        # )
        # self.theory.model_cont.metal_models["Si_add"].reset_coeffs(
        #     free_params, rank=self.rank
        # )

        for model in self.theory.model_cont.metal_models:
            self.theory.model_cont.metal_models[model].reset_coeffs(
                parameter_values, rank=self.rank
            )
