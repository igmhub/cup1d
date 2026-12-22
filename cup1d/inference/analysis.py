import time
import warnings
from pathlib import Path
import numpy as np
from cup1d.utils.mpi import get_comm

from cup1d.theory.factory import set_theory
from cup1d.emulator.factory import set_emulator
from cup1d.likelihood.parameters import set_free_likelihood_parameters, true_free_parameters
from cup1d.p1ds.factory import is_synthetic_data_label, set_p1d
from cup1d.configuration.args import Args
from cup1d.likelihood.likelihood import Likelihood
from cup1d.inference.fitter import Fitter
from cup1d.utils.otypes import history_otype
from cup1d.utils.utils import get_path_repo
from cup1d.utils.utils import create_print_function
from cup1d.utils.utils import split_string


def _warn_if_yaml_changed(args, recorded_path, payload, synthetic):
    """Warn when the recorded YAML now resolves to other settings."""
    if recorded_path is None or not recorded_path.exists():
        return
    try:
        if payload.get("config_loader") == "variation":
            current = Args.from_variation(recorded_path, verbose=False, synthetic=synthetic)
        else:
            current = Args.from_yaml(recorded_path, verbose=False, synthetic=synthetic)
    except Exception as error:  # a YAML that no longer loads is only informative here
        warnings.warn(f"could not compare with {recorded_path}: {error}", stacklevel=3)
        return
    frozen, now = args.to_config(), current.to_config()
    # where the result is written is not a setting of the fit (--path_out moves it)
    ignored = {"out_folder", "path_out"}
    changed = sorted(key for key in (set(frozen) | set(now)) - ignored
                     if frozen.get(key) != now.get(key))
    if changed:
        warnings.warn(
            f"{recorded_path} (with the current defaults) now differs from the "
            f"configuration frozen in the result in: {', '.join(changed)}. The "
            "frozen configuration is used.",
            stacklevel=3,
        )

class Analysis(object):
    """Assemble the P1D data, theory, likelihood, and inference driver.

    The constructor is MPI-aware: rank zero builds default emulators and data
    and sends the resulting objects to worker ranks.  A caller may instead
    inject already constructed data, archive, or emulator objects.

    Attributes
    ----------
    args : cup1d.configuration.args.Args
        Resolved analysis configuration.
    data : dict
        P1D data sets indexed by their configured labels.
    emulator : object
        Emulator selected by ``args.emulator_label`` or supplied explicitly.
    theory : object
        Fiducial theory object evaluated by the likelihood.
    like : cup1d.likelihood.likelihood.Likelihood
        Likelihood used for minimization and sampling.
    fitter : cup1d.inference.fitter.Fitter
        Object managing minimizer and sampler runs.
    """

    def __init__(
        self,
        args=None,
        data=None,
        archive=None,
        emulator=None,
        out_folder=None,
        create_output=True,
    ):
        """Initialize an analysis from configuration and optional components.

        Parameters
        ----------
        args : cup1d.configuration.args.Args, optional
            Resolved configuration.  When omitted, construct the CM2026
            baseline configuration.
        data : dict, optional
            Pre-built P1D data sets keyed by every label in
            ``args.data_label``.  If omitted, construct them with
            :func:`cup1d.p1ds.factory.set_p1d`.
        archive : object, optional
            Simulation archive passed while constructing P1D data.  It is not
            used when ``data`` is supplied.
        emulator : object, optional
            Pre-built emulator.  If omitted, resolve
            ``args.emulator_label`` through the emulator factory.
        out_folder : str or path-like, optional
            Directory used by :class:`Fitter` for result products.  Defaults
            to the output folder in ``args``.
        create_output : bool, default=True
            Whether the fitter may create its output directory.  Result
            restoration disables this to avoid modifying a saved run.
        """

        if args is None:
            # set default args to Chaves-Montero+26 analysis
            self.args = Args.from_baseline()
        else:
            self.args = args

        # options set to a non-default value that have no effect (once, rank 0)
        from cup1d.configuration.checks import warn_ineffective_options

        warn_ineffective_options(self.args)

        if out_folder is None:
            self.out_folder = self.args.out_folder
        else:
            self.out_folder = out_folder

        ## MPI stuff
        comm = get_comm()
        rank = comm.Get_rank()
        size = comm.Get_size()

        # create print function (only for rank 0)
        fprint = create_print_function(verbose=self.args.verbose)
        self.fprint = fprint

        if emulator is None:
            if rank == 0:
                self.fprint("----------")
                print(f"Setting emulator {self.args.emulator_label}", flush=True)
                self.emulator = set_emulator(
                    emulator_label=self.args.emulator_label,
                    projection=getattr(self.args, "projection", None),
                )
                self.fprint("Done setting emulator")
                self.fprint("----------")
                # distribute emulator to all ranks
                for irank in range(1, size):
                    comm.send(self.emulator, dest=irank, tag=(irank + 1) * 3)
            else:
                # receive emulator from ranks 0
                self.emulator = comm.recv(source=0, tag=(rank + 1) * 3)
        else:
            self.emulator = emulator

        free_parameters = set_free_likelihood_parameters(
            self.args, emulator_label=self.args.emulator_label
        )

        # A true theory is only needed to construct synthetic P1D data.
        needs_true_theory = data is None and any(
            is_synthetic_data_label(label) for label in self.args.data_label
        )
        if needs_true_theory:
            true_theory = set_theory(
                self.args,
                self.emulator,
                # the truth's own node count for every contaminant / systematic family
                true_free_parameters(self.args, free_parameters),
                fid_or_true="true",
                use_hull=getattr(self.args, "use_hull", True),
            )
        else:
            true_theory = None

        if data is None:
            if rank == 0:
                self.data = {}
                fprint("----------")
                fprint("Setting P1Ds")
                for data_label in self.args.data_label:
                    fprint("Setting P1D for", data_label)
                    self.data[data_label] = set_p1d(
                        self.args, data_label, theory=true_theory, archive=archive
                    )

                if self.args.exclude_redshifts:
                    for data_set in self.data.values():
                        data_set.exclude_redshifts(self.args.exclude_redshifts)
                fprint("Done setting P1Ds")
                fprint("----------")
                # distribute data to all tasks
                for irank in range(1, size):
                    comm.send(self.data, dest=irank, tag=(irank + 1) * 5)
            else:
                # get testing_data from task 0
                self.data = comm.recv(source=0, tag=(rank + 1) * 5)
        else:
            self.data = data

        zs = []
        for data_label in self.args.data_label:
            zs.append(self.data[data_label].z)
        zs = np.unique(np.concatenate(zs))

        self.theory = set_theory(
            self.args,
            self.emulator,
            free_parameters,
            fid_or_true="fid",
            use_hull=getattr(self.args, "use_hull", True),
            zs=zs,
        )

        self.like = Likelihood(
            self.data,
            self.theory,
            free_param_names=free_parameters,
            cov_factor=self.args.cov_factor,
            emu_cov_type=self.args.emu_cov_type,
            covariance_method=self.args.covariance_method,
            args=self.args,
        )

        self.fitter = Fitter(
            like=self.like,
            rootdir=self.out_folder,
            walkers_per_parameter=self.args.mcmc["n_walkers"],
            mpi_ensemble=self.args.mcmc.get("mpi_ensemble", "single"),
            backend=self.args.mcmc.get("backend", True),
            resume=self.args.mcmc.get("resume", True),
            nburn=self.args.mcmc["n_burn_in"],
            nsteps=self.args.mcmc["n_steps"],
            thin=self.args.mcmc["thin"],
            parallel=self.args.mcmc["parallel"],
            explore=self.args.mcmc["explore"],
            fix_cosmology=self.args.fix_cosmo,
            random_seed=self.args.mcmc["seed"],
            verbose=self.args.verbose,
            create_output=create_output,
        )
        # array backend (numpy | jax) and sampler (emcee | nuts); the
        # scientific settings do not depend on them
        backend = str(getattr(self.args, "numerical_backend", "numpy") or "numpy").lower()
        self.sampler = str(getattr(self.args, "sampler", "emcee") or "emcee").lower()
        if self.sampler not in ("emcee", "nuts"):
            raise ValueError(f"sampler must be 'emcee' or 'nuts', not {self.sampler!r}")
        self.fitter.set_numerical_backend(backend)
        if self.sampler == "nuts" and self.fitter.numerical_backend != "jax":
            raise ValueError("sampler: nuts needs numerical_backend: jax")

        #######################

    @classmethod
    def from_results(cls, filename, config_path=None, **analysis_options):
        """Reconstruct an analysis and restore a saved fit or sampler run.

        Parameters
        ----------
        filename : str or path-like
            NumPy result file produced by :class:`Fitter` with format version
            1.  Its recorded YAML path determines the reconstructed
            configuration.
        config_path : str or path-like, optional
            YAML to use instead of the recorded one, e.g. when the result was
            produced on another machine.  If omitted and the recorded path
            is missing, a file with the same name is searched for under the
            repository ``configs`` directory.
        **analysis_options
            Keyword arguments forwarded to :class:`Analysis`, except ``args``
            and ``create_output``.  Those are controlled by the saved result.

        Returns
        -------
        Analysis
            Rebuilt analysis whose fitter has restored the saved state and
            whose ``results_path`` identifies ``filename``.

        Raises
        ------
        ValueError
            If the file does not contain a supported minimizer or sampler
            result.
        FileNotFoundError
            If the YAML configuration recorded in the result is unavailable.
        TypeError
            If ``analysis_options`` attempts to override the reconstructed
            configuration or output-creation policy.
        """

        result_path = Path(filename).expanduser().resolve()
        payload = np.load(result_path, allow_pickle=True).item()
        if not isinstance(payload, dict) or payload.get("format_version") != 1:
            raise ValueError(f"Unsupported result file: {result_path}")
        result_type = payload.get("result_type")
        if result_type not in {"minimizer", "sampler"}:
            raise ValueError(f"Unknown result type: {result_type!r}")

        synthetic = bool(payload.get("synthetic", False))
        recorded = payload.get("config_path")
        recorded_path = None if recorded is None else Path(recorded).expanduser()
        if config_path is None and "config" in payload:
            # the frozen resolved configuration: independent of later changes
            # to the YAML or the defaults, programmatic overrides included
            args = Args(synthetic=synthetic, _frozen=True, **payload["config"])
            args.config_path = recorded
            args.config_loader = payload.get("config_loader", "yaml")
            _warn_if_yaml_changed(args, recorded_path, payload, synthetic)
        else:
            args = cls._args_from_recorded_yaml(payload, recorded_path, config_path, synthetic)
        if "args" in analysis_options or "create_output" in analysis_options:
            raise TypeError(
                "from_results reconstructs args from YAML and controls "
                "create_output"
            )
        analysis = cls(
            args=args, create_output=False, **analysis_options
        )
        analysis.fitter.restore_results(payload, result_path)
        analysis.results_path = str(result_path)
        return analysis

    @staticmethod
    def _args_from_recorded_yaml(payload, recorded_path, config_path, synthetic):
        """Arguments of a result without a frozen configuration (older files),
        or from an explicit ``config_path``."""
        if config_path is not None:
            config_path = Path(config_path).expanduser()
            if config_path != recorded_path:
                warnings.warn(
                    f"Using config_path={config_path} instead of the YAML "
                    f"recorded by the result ({recorded_path}).",
                    stacklevel=3,
                )
        elif recorded_path is not None and recorded_path.exists():
            config_path = recorded_path
        else:
            if recorded_path is None:
                raise FileNotFoundError("the result records no configuration; pass config_path=")
            matches = sorted(
                (Path(get_path_repo("cup1d")) / "configs").rglob(recorded_path.name)
            )
            config_path = matches[0] if len(matches) == 1 else recorded_path
            if config_path != recorded_path:
                warnings.warn(
                    f"YAML configuration recorded by the result "
                    f"({recorded_path}) does not exist; falling back to "
                    f"local file {config_path}. It may differ from the one "
                    f"used for the original run.",
                    stacklevel=3,
                )
        if not config_path.exists():
            raise FileNotFoundError(
                f"YAML configuration recorded by the result does not exist: "
                f"{recorded_path}; pass config_path= to override"
            )
        if payload.get("config_loader") == "variation":
            return Args.from_variation(config_path, verbose=False, synthetic=synthetic)
        return Args.from_yaml(config_path, verbose=False, synthetic=synthetic)

    def run_minimizer(
        self,
        p0,
        mask_pars=False,
        zmask=None,
        restart=False,
        estimate_errors=False,
        hessian_step=None,
        error_method=None,
    ):
        """Run Nelder--Mead on rank zero and broadcast its best-fit cube.

        Parameters
        ----------
        p0 : array-like
            Initial point in the fitter's sampling-coordinate convention.
        mask_pars : bool, default=False
            Request the Nelder--Mead parameter-masking behavior implemented
            by :meth:`Fitter.run_minimizer`.
        zmask : array-like, optional
            Redshift mask forwarded to the minimizer.
        restart : bool, default=False
            Forward restart handling to :meth:`Fitter.run_minimizer`.
        estimate_errors : bool, default=False
            Estimate parameter errors after minimization.
        hessian_step : float, optional
            Finite-difference displacement used for error estimation; default
            ``errors.step`` of the configuration.
        error_method : str, optional
            Error-estimation method understood by :class:`Fitter`; default
            ``errors.method`` of the configuration. The Nelder--Mead settings
            come from the ``minimizer`` section of the configuration.

        Notes
        -----
        The method returns ``None``.  The root rank saves results and every
        rank receives the resulting ``fitter.mle_cube``.
        """

        comm = get_comm()
        rank = comm.Get_rank()
        size = comm.Get_size()

        if rank == 0:
            self.fprint("----------")
            self.fprint("Running minimizer")
            # start fit from initial values; the errors are estimated after
            # the best fit is saved, so a failure there does not lose it
            self.fitter.run_minimizer(
                log_func_minimize=self.fitter.minus_log_prob,
                p0=p0,
                zmask=zmask,
                mask_pars=mask_pars,
                restart=restart,
                estimate_errors=False,
            )
            self._save_fit()
            if estimate_errors:
                try:
                    self.fitter.estimate_mle_errors(
                        hessian_step=hessian_step, zmask=zmask, method=error_method
                    )
                    self._save_fit()
                except ValueError as error:
                    # non-convex best fit (negative curvature eigenvalue): the fit stays saved without errors
                    print(f"WARNING: no errors for this best fit ({error})", flush=True)

            # distribute best_fit to all tasks
            for irank in range(1, size):
                comm.send(self.fitter.mle_cube, dest=irank, tag=(irank + 1) * 13)
        else:
            # get testing_data from task 0
            self.fitter.mle_cube = comm.recv(source=0, tag=(rank + 1) * 13)

    def _save_fit(self):
        """Save the current fit (rank 0; not when built with create_output=False)."""
        if self.fitter.save_directory is None:
            self.fprint("No output directory: results are not saved")
        elif hasattr(self.fitter, "chain"):
            self.fprint(f"Saving the results to folder {self.fitter.save_directory}")
            self.fitter.save_sampler_results()
        else:
            self.fprint(f"Saving the results to folder {self.fitter.save_directory}")
            self.fitter.save_minimizer_results()

    def run_sampler(self, pini=None, zmask=None, vectorize=None):
        """Run the configured sampler, optionally starting at a supplied point.

        Parameters
        ----------
        pini : array-like, optional
            Initial sampling-coordinate point.  Defaults to the current
            ``fitter.mle_cube``, normally produced by :meth:`run_minimizer`.
        zmask : array-like, optional
            Redshift mask forwarded to the fitter.
        vectorize : bool, optional
            Override the fitter's vectorized likelihood-evaluation setting.

        Notes
        -----
        ``sampler: emcee`` (default): all MPI ranks participate in sampling.
        ``sampler: nuts``: NumPyro NUTS on rank zero only
        (:meth:`Fitter.run_nuts`). Only rank zero saves result products. The
        method returns ``None``.
        """

        comm = get_comm()
        rank = comm.Get_rank()

        if rank == 0:
            start = time.time()
            self.fprint("----------")
            self.fprint("Running sampler")

        # make sure all tasks start at the same time
        if pini is None:
            pini = self.fitter.mle_cube

        if self.sampler == "nuts":
            if zmask is not None:
                raise ValueError("sampler: nuts does not support a redshift mask")
            # one process: NumPyro runs the chains (in parallel on host devices)
            if rank == 0:
                self.fitter.run_nuts(pini=pini, settings=getattr(self, "nuts_overrides", None))
        else:
            self.fitter.run_sampler(pini=pini, zmask=zmask, vectorize=vectorize)

        if rank == 0:
            end = time.time()
            multi_time = str(np.round(end - start, 2))
            self.fprint("Sampler run in " + multi_time + " s")

            self.fprint("----------")
            self.fprint("Saving data")
            self.fitter.save_sampler_results()

    def save_global_ic(self, fname=None):
        """Save the best-fit parameters as global initial conditions.

        Parameters
        ----------
        fname : str or path-like, optional
            Target filename for :func:`numpy.save`.  By default the standard
            ``cup1d/data/ics/{data_label}_{emulator_label}[_{variation}]_ic_global.npy``
            of this analysis, which the likelihood finds automatically.
            The saved dictionary is
            keyed by parameter family and each value has sorted ``'z'`` and
            ``'val'`` arrays and the family ``'otype'`` (log or linear values).  Free ``As`` and ``ns`` are stored as scalar
            ``{'val': x}`` entries.

        Raises
        ------
        ValueError
            If a free parameter cannot be associated with an IGM,
            contaminant, or systematic fiducial-node definition.

        Notes
        -----
        IGM, contaminant, and systematic parameters are stored by redshift
        node.  Without ``As`` and ``ns`` a fit restarted from this file would
        start from the fiducial cosmology, far from the best fit.
        """
        if fname is None:
            from cup1d.utils.ic_files import get_ic_path

            fname = get_ic_path(
                self.args.data_label,
                self.args.emulator_label,
                "global",
                getattr(self.args, "name_variation", None),
            )
            print("Saving initial conditions to", fname)
        out_dict = {}
        for name in self.fitter.like.free_params:
            if name in ["As", "ns"]:
                out_dict[name] = {"val": float(self.fitter.get_mle_value(name))}
                continue
            pname, iistr = split_string(name)
            ii = int(iistr)
            if pname in self.fitter.like.args.fid_igm:
                znode = self.fitter.like.args.fid_igm[pname + "_znodes"][ii]
            elif pname in self.fitter.like.args.fid_cont:
                znode = self.fitter.like.args.fid_cont[pname + "_znodes"][ii]
            elif pname in self.fitter.like.args.fid_syst:
                znode = self.fitter.like.args.fid_syst[pname + "_znodes"][ii]
            else:
                raise ValueError("pname not found:", pname)
            # print(pname, znode, self.fitter.mle[name])

            if pname not in out_dict:
                out_dict[pname] = {
                    "z": [],
                    "val": [],
                    "otype": history_otype(self.fitter.like.args, pname),
                }
            out_dict[pname]["z"].append(znode)
            out_dict[pname]["val"].append(self.fitter.get_mle_value(name))

        for key in out_dict:
            if "z" not in out_dict[key]:
                print(key, out_dict[key]["val"])
                continue
            out_dict[key]["z"] = np.array(out_dict[key]["z"])
            ind = np.argsort(out_dict[key]["z"])
            out_dict[key]["z"] = out_dict[key]["z"][ind]
            out_dict[key]["val"] = np.array(out_dict[key]["val"])[ind]

            print(key, out_dict[key]["val"])

        np.save(fname, out_dict)
