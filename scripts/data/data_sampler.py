import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

# os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["OMP_NUM_THREADS"] = "1"  # export OMP_NUM_THREADS=4
# numerical_backend: jax needs float64; sampler: nuts runs its chains on host
# CPU devices (chain_method: parallel). Set before JAX is first imported; a
# NumPy run never imports JAX.
os.environ.setdefault("JAX_ENABLE_X64", "1")
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count="
                      + str(max(1, (os.cpu_count() or 3) - 2)))
from cup1d.utils.mpi import get_comm
from cup1d.configuration import Args
from cup1d.inference import Analysis
from cup1d.utils.utils import get_path_repo

# --test: enough steps to exercise sampler, MPI, saving and chain products
TEST_BURN_IN = 10
TEST_STEPS = 20
TEST_FOLDER = "sampler_test"


def parse_arguments():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Run the minimizer and sampler for one configuration."
    )
    parser.add_argument(
        "configuration",
        nargs="?",
        default=None,
        help="YAML file (absolute or relative to the cup1d repository) or "
        "CM2026 variation name; omitted or 'None' runs the baseline.",
    )
    parser.add_argument(
        "--stage",
        choices=("all", "minimize", "sample", "plot"),
        default="all",
        help="'minimize': only the minimizer (rank 0; run with one task); "
        "'sample': only emcee, starting from the minimizer result given by "
        "--results (or the newest one of the configuration, minimizing first if "
        "there is none) and writing to its folder; 'plot': only the chain products "
        "(contours, traces, posterior figures) of the chain in --results "
        "(one task, no MPI needed); 'all' (default): both minimizer and sampler.",
    )
    parser.add_argument(
        "--results",
        default=None,
        help="With --stage sample: minimizer_results.npy, or the chain_N "
        "folder holding it, written by a --stage minimize run. Without it, "
        "--stage sample uses the newest chain_N of the configuration with a "
        "minimizer result, running the minimizer first if there is none.",
    )
    parser.add_argument(
        "--path_out",
        default=None,
        help="Root output directory of configurations with out_folder: null: results are "
        "written to <path_out>/<data_label>/<name_variation or fit_type>/<emulator_label>/chain_N. "
        "An explicit out_folder of the configuration is kept.",
    )
    # --stage sample: overrides of the configuration recorded in the result
    parser.add_argument("--n_steps", type=int, default=None,
                        help="With --stage sample: maximum production steps (mcmc.n_steps; the "
                        "chain stops earlier once converged). A larger value continues an "
                        "existing emcee_chain.h5.")
    parser.add_argument("--n_burn_in", type=int, default=None,
                        help="With --stage sample: burn-in steps (mcmc.n_burn_in); with "
                        "mcmc.adaptive_burn_in (default) the minimum discarded.")
    parser.add_argument("--n_walkers", type=int, default=None,
                        help="With --stage sample: TOTAL number of walkers (the configuration "
                        "gives walkers per parameter), rounded to a multiple of 2 x the MPI "
                        "ranks. An existing emcee_chain.h5 keeps its own walkers.")
    parser.add_argument("--init_scale", type=float, default=None,
                        help="With --stage sample: initial walkers drawn from init_scale^2 x "
                        "the Gauss-Newton covariance of the best fit (mcmc.init_scale). "
                        "Only used when the chain starts (not when it continues).")
    parser.add_argument("--moves", choices=("stretch", "de"), default=None,
                        help="With --stage sample: emcee proposal (mcmc.moves): 'stretch' "
                        "(emcee default) or 'de' (differential evolution, emcee DEMove).")
    parser.add_argument("--numerical_backend", choices=("numpy", "jax", "auto"), default=None,
                        help="With --stage sample: likelihood backend of the chain (numerical_backend), "
                        "instead of the one of the run's YAML; jax needs JAX_ENABLE_X64=1.")
    parser.add_argument("--burn_in", default=None,
                        help="With --stage plot: re-extract the chain from emcee_chain.h5 "
                        "discarding this many steps ('auto': the adaptive rule), re-save "
                        "sampler_results.npy and redo the figures. A chain stopped before "
                        "the end (no sampler_results.npy) is extracted from emcee_chain.h5 "
                        "and minimizer_results.npy anyway.")
    parser.add_argument(
        "--test",
        action="store_true",
        help=f"With --stage sample: short check run ({TEST_BURN_IN} burn-in + "
        f"{TEST_STEPS} steps) written to <chain_N>/{TEST_FOLDER}, leaving the "
        "production chain of chain_N untouched; started afresh every time.",
    )
    return parser.parse_args()


def main():
    ## MPI stuff
    comm = get_comm()
    rank = comm.Get_rank()
    size = comm.Get_size()

    arguments = parse_arguments()

    overrides = {name: getattr(arguments, name)
                 for name in ("n_steps", "n_burn_in", "n_walkers", "init_scale", "moves",
                              "numerical_backend")
                 if getattr(arguments, name) is not None}
    if (arguments.test or overrides) and arguments.stage != "sample":
        raise ValueError("--test, --n_steps, --n_burn_in, --n_walkers, --init_scale, --moves and "
                         "--numerical_backend are only available with --stage sample")
    if arguments.stage == "plot" or (arguments.stage == "sample" and arguments.results):
        # every rank checks the input, only rank 0 reports it (no 128 tracebacks)
        name = "minimizer_results.npy" if arguments.stage == "sample" else "sampler_results.npy"
        try:
            if arguments.stage == "plot" and _stopped_chain(arguments.results) is not None:
                name = None  # a stopped chain: products from emcee_chain.h5
            if name is not None:
                _result_file(arguments.results, name)
        except (FileNotFoundError, ValueError) as error:
            if rank == 0:
                print(f"ERROR: {error}\n  give the YAML instead of --results to run the "
                      "minimizer first when there is no result", file=sys.stderr, flush=True)
            sys.exit(1)
    if arguments.burn_in is not None and arguments.stage != "plot":
        raise ValueError("--burn_in is only available with --stage plot")
    if arguments.stage == "plot":
        plot_from_results(arguments.results, burn_in=arguments.burn_in)
        return
    if arguments.stage == "sample" and arguments.results:
        run_sampler_from_results(arguments.results, rank, test=arguments.test,
                                 overrides=overrides)
        return

    args = load_configuration(arguments.configuration, arguments.path_out, rank)
    if arguments.stage == "sample":
        # the newest minimizer result of this configuration, or a new minimization
        results = latest_minimizer_result(args.out_folder)
        if results is None:
            if rank == 0:
                print(f"No minimizer_results.npy in {args.out_folder}/chain_*: "
                      "running the minimizer first", flush=True)
            analysis = minimize(args, rank)
            results = Path(analysis.fitter.save_directory) / "minimizer_results.npy"
            del analysis
            comm.Barrier()  # rank 0 has written the result
        elif rank == 0:
            print(f"Newest minimizer result of the configuration: {results}", flush=True)
        run_sampler_from_results(results, rank, test=arguments.test, overrides=overrides)
        return

    analysis = minimize(args, rank)
    if arguments.stage == "minimize":
        return
    analysis.run_sampler()

    if rank == 0:
        chain_products(analysis)


def load_configuration(configuration, path_out, rank):
    """Args of a YAML (absolute or relative to the repository) or variation name."""
    options = {}
    if path_out is not None:
        # path_out roots the derived folder of configurations with out_folder: null;
        # an explicit out_folder is kept (configurations of the same data sets that
        # differ otherwise, e.g. with and without ic_correction, would share the
        # derived folder and pick up each other's minimizer result)
        options = {"path_out": path_out}
    if configuration is not None and configuration.endswith(".yaml"):
        config_path = Path(configuration)
        if not config_path.is_absolute():
            config_path = Path(get_path_repo("cup1d")) / config_path
        return Args.from_yaml(config_path, verbose=(rank == 0), **options)
    return Args.from_variation(configuration, **options)


def minimize(args, rank):
    """Minimizer (rank 0) with Gauss-Newton errors in a new chain_N folder."""
    analysis = Analysis(args, out_folder=args.out_folder)
    # restart from this configuration's own latest fit when there is one
    # (earlier chain_N folder of the same out_folder); the IC file and
    # initial_sampling_values are only the fallback
    previous = latest_saved_fit(analysis.fitter.save_directory)
    if previous is not None:
        if rank == 0:
            print(f"Starting from the saved fit {previous}", flush=True)
        input_pars = analysis.fitter.initial_parameters_from_results(previous)
        initial_values = {}
    else:
        input_pars = analysis.fitter.initial_parameters()
        initial_values = args.initial_sampling_values

    # initial_sampling_values are unit-cube coordinates keyed by parameter name
    for name, value in initial_values.items():
        if name not in input_pars:
            raise ValueError(
                f"Initial sampling value provided for unknown parameter {name}"
            )
        input_pars[name]["value"] = analysis.fitter.value_from_cube(name, value)

    # Gauss-Newton errors: saved with the fit, and the walkers of the sampler start from them
    analysis.run_minimizer(input_pars, restart=True, estimate_errors=True)
    if rank == 0:
        print(
            f"Minimizer done: chi2 = {analysis.fitter.mle_chi2:.2f}, "
            f"results in {analysis.fitter.save_directory}",
            flush=True,
        )
    return analysis


def latest_minimizer_result(out_folder):
    """``minimizer_results.npy`` of the highest-numbered chain_N of out_folder, or None."""
    found = [(int(folder.name.removeprefix("chain_")), folder / "minimizer_results.npy")
             for folder in Path(out_folder).glob("chain_*")
             if folder.name.removeprefix("chain_").isdigit()
             and (folder / "minimizer_results.npy").is_file()]
    return max(found)[1] if found else None


def chain_products(analysis):
    """Contours, summary, log-probability traces and posterior figures of a chain."""
    import matplotlib

    matplotlib.use("Agg")
    import numpy as np

    from cup1d.postprocessing.chains.products import write_chain_products
    from cup1d.postprocessing.io import save_figure
    from cup1d.postprocessing.posterior import PosteriorPlotter
    from cup1d.postprocessing.primitives import plot_traces

    folder = analysis.fitter.save_directory
    write_chain_products(folder)
    lnprob = np.load(os.path.join(folder, "lnprob.npy"))
    save_figure(plot_traces(lnprob, ylabel=r"$\ln P$", show_mean=True), os.path.join(folder, "lnprob"),
                close=True)
    full = os.path.join(folder, "emcee_chain.h5")
    if os.path.isfile(full):
        save_figure(full_lnprob_figure(full, analysis.fitter.nburn, minimizer_log_prob(analysis),
                                       n_params=analysis.fitter.ndim),
                    os.path.join(folder, "lnprob_full"), close=True)
    PosteriorPlotter.from_analysis(analysis).plot_all()


def latest_saved_fit(save_directory):
    """Newest result of an earlier ``chain_N`` sibling of ``save_directory``.

    Returns the ``minimizer_results.npy`` (or ``sampler_results.npy``) of the
    highest-numbered earlier ``chain_N`` folder that has one, or ``None``.
    """
    current = Path(save_directory)
    folders = []
    for folder in current.parent.glob("chain_*"):
        suffix = folder.name.removeprefix("chain_")
        if folder != current and suffix.isdigit():
            folders.append((int(suffix), folder))
    for _, folder in sorted(folders, reverse=True):
        for name in ("minimizer_results.npy", "sampler_results.npy"):
            if (folder / name).is_file():
                return folder / name
    return None


def _result_file(results, name):
    """``results`` itself, or ``<results>/<name>`` when it is a folder."""
    if results is None:
        raise ValueError("this stage needs --results")
    results = Path(results)
    if results.is_dir():
        results = results / name
    if not results.is_file():
        message = f"No {name} at {results}"
        chain = results.parent if results.suffix == ".npy" else results
        if chain.is_dir():
            message += f"\n  files in {chain}: {sorted(f.name for f in chain.iterdir()) or 'none'}"
        else:
            message += f"\n  {chain} does not exist (copy the minimizer folder there first)"
        found = sorted(str(f.parent) for f in chain.parent.glob(f"chain_*/{name}"))
        message += f"\n  folders in {chain.parent} with {name}: " + (
            "\n    " + "\n    ".join(found) if found else "none")
        raise FileNotFoundError(message)
    return results


def minimizer_log_prob(analysis):
    """ln P of the minimizer's best fit, on the chain's scale (``fitter.log_prob``), or None."""
    cube = getattr(analysis.fitter, "mle_cube", None)
    if cube is None:
        return None
    try:
        return float(analysis.fitter.log_prob(cube))
    except Exception as error:  # the trace is still useful without the line
        print(f"minimizer ln P not computed: {error!r}", flush=True)
        return None


def full_lnprob_figure(path, burn_in, lnp_minimizer=None, n_params=None):
    """Median and 10-90 per cent band of ln P over the walkers, every stored
    step of ``emcee_chain.h5``, with the burn-in used marked (zoom on the end).

    With ``lnp_minimizer``, the ln P of the minimizer's best fit; with
    ``n_params`` as well, the expected mean ln P of the samples, minimizer
    - n_params / 2 (a Gaussian posterior in which every parameter is
    constrained by the data; parameters set by their priors lower it less)."""
    import h5py
    import matplotlib.pyplot as plt
    import numpy as np

    with h5py.File(path, "r") as handle:
        group = handle[list(handle.keys())[0]]
        n = int(group.attrs["iteration"])
        every = max(1, n // 3000)
        log_prob = group["log_prob"][:n:every]
    steps = np.arange(0, n, every)[: len(log_prob)]
    low, median, high = np.percentile(log_prob, [10, 50, 90], axis=1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(steps, low, high, color="C0", alpha=0.3, label="10-90%")
    ax.plot(steps, median, color="C0", label="median")
    ax.axvline(burn_in, color="k", ls="--", label=f"burn-in {burn_in}")
    late = steps >= min(burn_in, n // 4)
    top = np.nanmax(high[late])
    if lnp_minimizer is not None and np.isfinite(lnp_minimizer):
        ax.axhline(lnp_minimizer, color="C3", lw=1.2, label=f"minimizer {lnp_minimizer:.2f}")
        top = max(top, lnp_minimizer)
        if n_params:
            expected = lnp_minimizer - 0.5 * n_params
            ax.axhline(expected, color="C2", lw=1.2, ls=":",
                       label=f"expected mean, minimizer $-$ {n_params}/2")
    bottom = np.nanmin(low[late])
    if lnp_minimizer is not None and n_params and np.isfinite(lnp_minimizer):
        bottom = min(bottom, lnp_minimizer - 0.5 * n_params)
    span = top - bottom
    # room for the legend below the curves
    ax.set_ylim(bottom - 0.9 * span, top + 0.15 * span)
    ax.set_xlabel("step")
    ax.set_ylabel(r"$\ln P$")
    ax.legend(loc="lower center", ncol=3, fontsize=8)
    fig.tight_layout()
    return fig


def _stopped_chain(results):
    """``minimizer_results.npy`` of a chain folder with ``emcee_chain.h5`` but no
    ``sampler_results.npy`` (a job stopped before the end), or None."""
    folder = Path(results) if results is not None else None
    if folder is None:
        return None
    if folder.is_file():
        folder = folder.parent
    if (folder.is_dir() and not (folder / "sampler_results.npy").is_file()
            and (folder / "emcee_chain.h5").is_file() and (folder / "minimizer_results.npy").is_file()):
        return folder / "minimizer_results.npy"
    return None


def plot_from_results(results, burn_in=None):
    """Chain products of a chain (``sampler_results.npy``).

    ``burn_in`` (steps, or ``"auto"`` for the adaptive rule): first extract the
    chain again from ``emcee_chain.h5`` with that burn-in and save it. A chain
    stopped before the end (``emcee_chain.h5`` and ``minimizer_results.npy``,
    no ``sampler_results.npy``) is extracted with the adaptive rule (or
    ``burn_in``) and its ``sampler_results.npy`` written first.
    """
    stopped = _stopped_chain(results)
    if stopped is not None:
        print(f"no sampler_results.npy: extracting the stored chain of {stopped.parent}", flush=True)
        analysis = Analysis.from_results(stopped)
        refresh_sampler_settings(analysis, 0)
        analysis.fitter.save_directory = str(stopped.parent.resolve())
        analysis.fitter.reload_chain(None if burn_in in (None, "auto") else int(burn_in))
        analysis.fitter.save_sampler_results()
        chain_products(analysis)
        return
    analysis = Analysis.from_results(_result_file(results, "sampler_results.npy"))
    if burn_in is not None:
        # current burn-in settings (burn_in_min_tau, n_burn_in), not those frozen in the result,
        # whose restored burn-in would otherwise act as the minimum
        refresh_sampler_settings(analysis, 0)
        analysis.fitter.reload_chain(None if str(burn_in) == "auto" else int(burn_in))
        analysis.fitter.save_sampler_results()
    chain_products(analysis)


# sampler settings taken from the current configuration when sampling from a
# saved minimizer result (they do not change the best fit); seed, parallel
# and explore stay those of the result
REFRESHED_MCMC = ("n_burn_in", "n_steps", "n_walkers", "n_walkers_total", "n_walkers_gpu",
                  "stored_steps_per_walker", "progress_every", "h5_flush_every", "thin", "init_scale", "init_rms", "init_max_sigma", "init_region_prob",
                  "mpi_ensemble", "backend", "resume", "converged_steps_over_tau",
                  "convergence_check_every", "convergence_first_check", "convergence_tau_rtol", "moves",
                  "adaptive_burn_in", "burn_in_min_tau", "adaptive_thin")


def _recorded_yaml(args):
    """The YAML of a result: its recorded path, or the same name under configs/."""
    recorded = getattr(args, "config_path", None)
    if recorded is None:
        return None
    path = Path(recorded).expanduser()
    if path.is_file():
        return path
    matches = sorted((Path(get_path_repo("cup1d")) / "configs").rglob(path.name))
    return matches[0] if len(matches) == 1 else None


def refresh_sampler_settings(analysis, rank):
    """Sampler settings of the current defaults and of the run's YAML.

    A minimizer result freezes the whole configuration, sampler settings
    included; those do not affect the best fit, so the chain uses the current
    CM2026 defaults with the ``mcmc`` entries of the run's own YAML on top.
    """
    import yaml
    from cup1d.configuration.cm2026 import make_cm2026_defaults

    defaults = make_cm2026_defaults()["mcmc"]  # mcmc is a general option (same for every kind of run)
    settings = {key: defaults[key] for key in REFRESHED_MCMC if key in defaults}
    path = _recorded_yaml(analysis.args)
    if path is not None:
        own = (yaml.safe_load(path.read_text()) or {}).get("mcmc") or {}
        settings.update({key: value for key, value in own.items() if key in REFRESHED_MCMC})
    elif rank == 0:
        print("Run YAML not found: sampler settings from the current defaults only", flush=True)
    analysis.args.mcmc.update(settings)
    fitter = analysis.fitter
    fitter.nburn, fitter.nsteps, fitter.thin = (settings["n_burn_in"], settings["n_steps"],
                                                settings["thin"])
    total = int(settings.get("n_walkers_total") or 0) or int(settings["n_walkers"]) * fitter.ndim
    fitter.nwalkers = max(total, 2 * fitter.ndim + 1)
    fitter.mpi_ensemble = settings.get("mpi_ensemble", fitter.mpi_ensemble)
    fitter.backend = settings.get("backend", fitter.backend)
    fitter.resume = settings.get("resume", fitter.resume)
    if rank == 0:
        print(f"Sampler settings: current defaults + {path if path else 'no YAML'}: "
              + ", ".join(f"{key} = {settings[key]}" for key in
                          ("n_burn_in", "n_steps", "n_walkers", "init_scale", "thin")), flush=True)


def refresh_backend_settings(analysis, rank):
    """``numerical_backend``, ``sampler`` and ``nuts`` of the defaults and the run's YAML.

    As the ``mcmc`` settings, they do not change the best fit, so a chain from
    a saved minimizer result uses the current choice of its YAML.
    """
    import yaml
    from cup1d.configuration.cm2026 import make_cm2026_defaults, make_cm2026_synth_defaults

    synthetic = bool(getattr(analysis.args, "synthetic", False))
    defaults = make_cm2026_synth_defaults() if synthetic else make_cm2026_defaults()
    settings = {key: defaults[key] for key in ("numerical_backend", "sampler", "nuts")}
    settings["nuts"] = dict(settings["nuts"])
    path = _recorded_yaml(analysis.args)
    if path is not None:
        own = yaml.safe_load(path.read_text()) or {}
        for key in ("numerical_backend", "sampler"):
            if key in own:
                settings[key] = own[key]
        settings["nuts"].update(own.get("nuts") or {})
    if settings["sampler"] == "nuts" and settings["numerical_backend"] == "numpy":
        raise ValueError("sampler: nuts needs numerical_backend: jax")
    like_args = getattr(analysis.fitter.like, "args", None)
    for target in {id(analysis.args): analysis.args, id(like_args): like_args}.values():
        if target is None:
            continue
        for key, value in settings.items():
            setattr(target, key, value)
            resolved = getattr(target, "_resolved_config", None)
            if resolved is not None:  # saved with the result (to_config)
                resolved[key] = value
    analysis.sampler = settings["sampler"]
    if settings["numerical_backend"] != getattr(analysis.fitter, "numerical_backend", "numpy"):
        analysis.fitter.set_numerical_backend(settings["numerical_backend"])
    if rank == 0:
        print(f"Backend {settings['numerical_backend']}, sampler {settings['sampler']}"
              + (f", NUTS settings {settings['nuts']}" if settings["sampler"] == "nuts" else ""),
              flush=True)


def apply_sampler_overrides(analysis, overrides, rank):
    """Change the chain settings of a rebuilt analysis (``--n_steps`` ...).

    The settings are changed in the fitter and in the configuration, so the
    saved ``sampler_results.npy`` records the values the chain was run with.
    """
    fitter, mcmc = analysis.fitter, analysis.args.mcmc
    if "n_steps" in overrides:
        fitter.nsteps = mcmc["n_steps"] = overrides["n_steps"]
    if "n_burn_in" in overrides:
        fitter.nburn = mcmc["n_burn_in"] = overrides["n_burn_in"]
    if "n_walkers" in overrides:
        minimum = 2 * fitter.ndim + 1
        if overrides["n_walkers"] < minimum:
            raise ValueError(f"--n_walkers must be at least {minimum} for {fitter.ndim} parameters")
        fitter.nwalkers = overrides["n_walkers"]
    if "init_scale" in overrides:
        mcmc["init_scale"] = overrides["init_scale"]
        like_args = getattr(fitter.like, "args", None)
        if like_args is not None and like_args is not analysis.args:
            like_args.mcmc["init_scale"] = overrides["init_scale"]
    if "moves" in overrides:
        # read by the fitter from the likelihood's configuration
        mcmc["moves"] = overrides["moves"]
        like_args = getattr(fitter.like, "args", None)
        if like_args is not None and like_args is not analysis.args:
            like_args.mcmc["moves"] = overrides["moves"]
    if rank == 0 and overrides:
        print("Sampler settings from the command line: "
              + ", ".join(f"{name} = {value}" for name, value in overrides.items()), flush=True)


def run_sampler_from_results(results, rank, test=False, overrides=None):
    """Run emcee from a saved minimizer result, writing next to it.

    With ``test`` the chain is short and goes to the ``TEST_FOLDER``
    subfolder of the result's folder, so the production chain (and its
    resumable ``emcee_chain.h5``) is not touched.
    """
    results = _result_file(results, "minimizer_results.npy")

    # the configuration is the one recorded in the result; the sampler starts
    # at its best fit and saves to the same chain_N folder
    analysis = Analysis.from_results(results)
    refresh_sampler_settings(analysis, rank)
    refresh_backend_settings(analysis, rank)
    backend = (overrides or {}).get("numerical_backend")
    configured = analysis.fitter.numerical_backend
    if backend is not None and backend != configured:
        for target in {id(analysis.args): analysis.args, id(analysis.fitter.like.args): analysis.fitter.like.args}.values():
            target.numerical_backend = backend
            resolved = getattr(target, "_resolved_config", None)
            if resolved is not None:
                resolved["numerical_backend"] = backend
        analysis.fitter.set_numerical_backend(backend)
        if rank == 0:
            print(f"Backend {backend} (--numerical_backend, instead of {configured} from the YAML)",
                  flush=True)
    apply_sampler_overrides(analysis, overrides or {}, rank)
    if test:
        fitter = analysis.fitter
        # NUTS: a few warmup and stored draws per chain
        analysis.nuts_overrides = {"num_warmup": TEST_BURN_IN, "num_samples": TEST_STEPS}
        fitter.nburn, fitter.nsteps = TEST_BURN_IN, TEST_STEPS
        fitter.thin = 1  # keep every test step (production thin would leave ~1)
        fitter.resume = False  # a test always starts again
        fitter.save_directory = str(results.parent.resolve() / TEST_FOLDER)
        if rank == 0:
            os.makedirs(fitter.save_directory, exist_ok=True)
        get_comm().Barrier()
    if rank == 0:
        print(
            f"Sampling from {results} (chi2 = {analysis.fitter.mle_chi2:.2f})"
            + (f", TEST run: {TEST_BURN_IN} burn-in + {TEST_STEPS} steps "
               f"in {analysis.fitter.save_directory}" if test else ""),
            flush=True,
        )
    lock = acquire_chain_lock(analysis.fitter.save_directory, rank)
    try:
        analysis.run_sampler()
        if rank == 0:
            chain_products(analysis)
    finally:
        if rank == 0 and lock is not None:
            lock.unlink(missing_ok=True)


LOCK_NAME = "emcee_chain.lock"


def _lock_owner():
    """Identity of this run: Slurm job (array task) if any, host and pid."""
    job = os.environ.get("SLURM_JOB_ID")
    if os.environ.get("SLURM_ARRAY_JOB_ID"):
        job = f"{os.environ['SLURM_ARRAY_JOB_ID']}_{os.environ.get('SLURM_ARRAY_TASK_ID', '')}"
    return {"job": job, "host": socket.gethostname(), "pid": os.getpid(),
            "started": time.strftime("%Y-%m-%d %H:%M:%S")}


def _owner_alive(owner):
    """Whether the run that wrote a lock is still running."""
    job = owner.get("job")
    if job:
        try:
            state = subprocess.run(["squeue", "-h", "-j", job, "-o", "%T"], capture_output=True,
                                   text=True, timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return True  # cannot tell: assume alive, never risk two writers
        return state != ""
    if owner.get("host") == socket.gethostname():
        try:
            os.kill(int(owner["pid"]), 0)
        except (OSError, ValueError, KeyError):
            return False
        return True
    return True  # another host without Slurm: cannot tell


def acquire_chain_lock(directory, rank):
    """Refuse to sample if another live run writes this chain folder.

    Two runs on the same ``emcee_chain.h5`` (e.g. a debug check still running
    when the production job starts) would corrupt it. Rank 0 writes
    ``emcee_chain.lock`` with the job, host and pid; a lock left by a run that
    is no longer alive is replaced with a warning. Every rank exits if the
    folder is in use.
    """
    path = Path(directory) / LOCK_NAME
    message = None
    if rank == 0:
        if path.exists():
            try:
                owner = json.loads(path.read_text())
            except (OSError, ValueError):
                owner = {}
            if _owner_alive(owner):
                message = (f"ERROR: {path} is held by a running job ({owner}); two runs would "
                           "write the same emcee_chain.h5. Wait for it or cancel it; remove "
                           "the lock only if that run is dead.")
            else:
                print(f"WARNING: replacing the stale lock {path} ({owner})", flush=True)
        if message is None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_lock_owner()))
    message = get_comm().bcast(message, root=0)
    if message is not None:
        if rank == 0:
            print(message, file=sys.stderr, flush=True)
        sys.exit(1)
    return path if rank == 0 else None


if __name__ == "__main__":
    main()
