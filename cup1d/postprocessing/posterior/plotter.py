"""One object that writes every posterior figure of a run."""

from pathlib import Path
import traceback

import matplotlib.pyplot as plt
import numpy as np

from cup1d.postprocessing.style import apply_house_style

from cup1d.postprocessing.posterior import contaminants as cont
from cup1d.postprocessing.posterior import histories, parameters, star
from cup1d.postprocessing.posterior.p1d import plot_best_fit


class PosteriorPlotter:
    """Write the standard figures of a posterior to a folder.

    The figures only need weighted samples and, for the derived histories,
    the static cup1d IGM and contaminant models; no emulator or likelihood is
    evaluated, except for the best-fit P1D (whose bins the caller computes).

    Parameters
    ----------
    samples : PosteriorSamples
        Posterior in native cup1d names.
    out_folder : str or path-like
        Output folder (created if needed).
    igm : object, optional
        cup1d IGM model (IGM histories, mean flux of the metal terms).
    contaminants : Contaminants, optional
        cup1d contaminant model (metal and HCD figures).
    syst_znodes : mapping, optional
        Systematics family (e.g. ``"R_coeff"``) to its node redshifts.
    igm_znodes : mapping, optional
        IGM quantity (``mF``, ``T0``, ...) to the redshifts of its parameter
        nodes; the IGM histories are then drawn as node intervals and drawn
        curves (see :func:`histories.draw_node_posterior`).
    z_range : tuple of float, default=(2.2, 4.2)
        Redshift range of the IGM histories.
    k_range : tuple of float, default=(1e-3, 0.04)
        Wavenumber range (s/km) of the contamination figures.
    dkms_diMpc : callable, optional
        ``H(z)/(1+z)`` in km/s/Mpc, to show the DESI DR1 temperature and
        pressure scale (whose samples are stored in Mpc units).
    best_fit : mapping, optional
        Best-fitting point in native names, drawn on the histories.
    n_model_samples : int, default=4000
        Posterior draws used for the derived histories and contamination.
    seed : int, default=0
        Seed of those draws.
    fontsize : float, default=16
        Base font size.
    formats : sequence of str, default=("png", "pdf")
        File formats written.
    log : callable, default=print
        Progress messages.
    fitter : cup1d fitter, optional
        Fitter of the run (likelihood and chain folder), needed by
        :meth:`best_fit_minimizer`; :meth:`from_analysis` passes it.
    reference : mapping, optional
        Posterior overlaid on ``star_posterior`` (see
        :func:`~cup1d.postprocessing.posterior.star.plot_star_posterior`);
        :meth:`from_analysis` uses the DESI DR1 baseline chain.
    """

    def __init__(self, samples, out_folder, igm=None, contaminants=None, syst_znodes=None,
                 z_range=(2.2, 4.2), k_range=(1e-3, 0.04), dkms_diMpc=None, best_fit=None,
                 n_model_samples=4000, seed=0, fontsize=16, formats=("png", "pdf"), log=print,
                 reference=None, truth=None, star_truth=None, igm_znodes=None, fitter=None,
                 param_truth=None, param_otypes=None, param_soft_floors=None):
        self.samples = samples
        self.fitter = fitter
        self.truth = truth
        self.star_truth = star_truth
        # true parameter values of a mock or forecast (params_vs_star), None for data
        self.param_truth = param_truth
        # sampled otype per parameter: params_vs_star shows the amplitudes as A
        self.param_otypes = dict(param_otypes or {})
        self.param_soft_floors = dict(param_soft_floors or {})  # {family: A0} of exp_soft families
        self.reference = reference
        self.out = Path(out_folder)
        self.out.mkdir(parents=True, exist_ok=True)
        self.igm = igm
        self.contaminants = contaminants
        self.syst_znodes = syst_znodes or {}
        self.igm_znodes = igm_znodes or {}
        self.z_range = z_range
        self.k_range = k_range
        self.dkms_diMpc = dkms_diMpc
        self.best_fit = best_fit
        self.n_model_samples = n_model_samples
        self.seed = seed
        self.fontsize = fontsize
        self.formats = tuple(formats)
        self.log = log
        self._draws = None
        apply_house_style()

    @classmethod
    def from_analysis(cls, analysis, out_folder=None, samples=None, thin=1, **kwargs):
        """Plotter of a native cup1d run, with the models of its likelihood.

        Parameters
        ----------
        analysis : cup1d.inference.analysis.Analysis
            Analysis whose sampler wrote ``analysis.fitter.save_directory``
            (or rebuilt with :meth:`~cup1d.inference.analysis.Analysis.from_results`).
        out_folder : str or path-like, optional
            Output folder (default: the chain folder).
        samples : PosteriorSamples, optional
            Samples (default: read from the chain folder, star parameters as
            stored).
        thin : int, default=1
            Thinning when reading the samples.
        **kwargs
            Further :class:`PosteriorPlotter` options.
        """
        from cup1d.postprocessing.posterior.samples import PosteriorSamples

        folder = analysis.fitter.save_directory
        if samples is None:
            samples = PosteriorSamples.from_cup1d_folder(folder, thin=thin,
                                                         blinded=analysis.like.blind.is_blinded)
        like = analysis.like
        data = next(iter(like.data.values()))
        znodes = {name[: -len("_znodes")]: values for name, values in analysis.args.fid_syst.items()
                  if name.endswith("_znodes")}
        kwargs.setdefault("z_range", (float(min(data.z)), float(max(data.z))))
        kwargs.setdefault("syst_znodes", znodes)
        from cup1d.postprocessing.fit.igm import NODE_KEYS

        fid_igm = getattr(analysis.args, "fid_igm", {}) or {}
        kwargs.setdefault("igm_znodes", {q: fid_igm[key] for q, key in NODE_KEYS.items() if key in fid_igm})
        if "truth" not in kwargs:
            truth, notes = histories.mock_igm_truth(data)
            for note in notes:
                kwargs.get("log", print)(note)
            kwargs["truth"] = truth
        if "star_truth" not in kwargs:
            kwargs["star_truth"] = cls._star_truth(like, samples)
        if "param_truth" not in kwargs and kwargs["star_truth"] is not None:
            # same condition as the star truth: a mock or forecast, not blinded
            truth = (getattr(like, "truth", None) or {}).get("like_params") or {}
            # IGM node truths are finite only when the true IGM is the fiducial one of the fit (forecasts; the
            # likelihood sets them to NaN otherwise, the IGM truth of a simulation being a history: igm_histories)
            kwargs["param_truth"] = {**{k: float(v) for k, v in truth.items()
                                        if np.ndim(v) == 0 and np.isfinite(v)},
                                     **kwargs["star_truth"]}
        if "reference" not in kwargs:
            kwargs["reference"] = cls._dr1_reference(like, kwargs.get("log", print))
        kwargs.setdefault("fitter", analysis.fitter)
        if "param_otypes" not in kwargs:
            from cup1d.utils.otypes import parameter_otypes

            kwargs["param_otypes"] = parameter_otypes(analysis.args, list(like.free_params))
        if "param_soft_floors" not in kwargs:
            from cup1d.utils.otypes import soft_floor

            fid_cont = getattr(analysis.args, "fid_cont", {}) or {}
            kwargs["param_soft_floors"] = {f"HCD_damp{i}": soft_floor(fid_cont, f"HCD_damp{i}") for i in range(1, 5)}
        return cls(samples, out_folder or folder, igm=like.theory.model_igm,
                   contaminants=like.theory.model_cont, **kwargs)

    @staticmethod
    def _star_truth(like, samples):
        """Delta2_star and n_star of the truth of a mock or forecast (None for data)."""
        truth = (getattr(like, "truth", None) or {}).get("like_params") or {}
        values = {name: truth.get(name) for name in ("Delta2_star", "n_star")}
        if any(v is None or not np.isfinite(v) for v in values.values()):
            return None
        if samples.blinded:
            # the truth is unblinded: drawing it on blinded samples would unblind them
            return None
        return {name: float(v) for name, v in values.items()}

    @staticmethod
    def _dr1_reference(like, log=print):
        """DR1 baseline star samples blinded like ``like`` (None if unavailable)."""
        from cup1d.postprocessing.literature import dr1_chain_directory, dr1_star_reference

        from cup1d.inference.derived import has_star_samples

        folder = dr1_chain_directory()
        if not has_star_samples(folder):
            log(f"star_posterior without the DR1 baseline: no chain at {folder}")
            return None
        blinding = like.blind if like.blind.is_blinded else None
        return dr1_star_reference(blinding)

    @property
    def draws(self):
        """Unit-weight posterior draws for the derived quantities (cached)."""
        if self._draws is None:
            self._draws = self.samples.subsample(self.n_model_samples, self.seed)
        return self._draws

    def save(self, fig, name):
        """Save a figure in every format, close it, and return the paths."""
        paths = []
        for fmt in self.formats:
            path = self.out / f"{name}.{fmt}"
            fig.savefig(path, bbox_inches="tight", dpi=150 if fmt == "png" else None)
            paths.append(path)
        plt.close(fig)
        self.log(f"wrote {self.out / name}.{{{','.join(self.formats)}}}")
        return paths

    # ----- individual figures -------------------------------------------------

    def star_posterior(self):
        """``star_posterior``: Delta2_star and n_star with 16/50/84 titles (stored chain)."""
        return self.save(star.plot_star_posterior(self.samples, fontsize=self.fontsize,
                                                  reference=self.reference, truth=self.star_truth),
                         "star_posterior")

    def star_literature(self):
        """``star_literature``: comparison with SDSS/BOSS/eBOSS and DESI DR1 (Gaussian)."""
        if self.samples.blinded:
            self.log("star_literature skipped: the star parameters are blinded (unblind to compare)")
            return []
        return self.save(star.plot_star_literature(self.samples, fontsize=self.fontsize),
                         "star_literature")

    def parameters_vs_star(self, max_columns=6, include_cosmology=False, amplitudes=False, raw=False):
        """``params_vs_star_<group>``: every parameter group against the star parameters.

        ``raw=True`` draws the unsmoothed 2D histograms instead of the contours (debugging: secondary modes,
        ridges, prior edges) and adds ``_raw`` to the names.

        By default in the sampled coordinates; ``amplitudes=True`` shows the metal and HCD amplitudes as A
        (``exp``, ``exp_soft``, ``square`` otypes; :func:`parameters.amplitude_otype_transforms`) and saves the
        figures as ``params_vs_star_<group>_amplitudes``.
        """
        paths = []
        for group, names in parameters.group_parameters(self.samples, include_cosmology=include_cosmology).items():
            chunks = [names[i:i + max_columns] for i in range(0, len(names), max_columns)]
            for n, chunk in enumerate(chunks):
                suffix = f"_{n}" if len(chunks) > 1 else ""
                slug = "".join(c if c.isalnum() else "_" for c in group.replace("$", "")).strip("_").lower()
                transforms = (parameters.amplitude_otype_transforms(chunk, self.param_otypes, self.param_soft_floors)
                              if amplitudes else None)
                fig = parameters.plot_parameters_vs_star(self.samples, chunk, title=group, fontsize=self.fontsize,
                                                         truth=self.param_truth, transforms=transforms, raw=raw)
                paths += self.save(fig, f"params_vs_star_{slug}{suffix}" + ("_amplitudes" if amplitudes else "")
                                   + ("_raw" if raw else ""))
        return paths

    def parameters_vs_star_raw(self, **kwargs):
        """``params_vs_star_<group>_raw``: :meth:`parameters_vs_star` with unsmoothed 2D histograms."""
        return self.parameters_vs_star(raw=True, **kwargs)

    def correlation(self):
        """``correlation_matrix``: weighted correlations of all parameters."""
        return self.save(parameters.plot_correlation_matrix(self.samples), "correlation_matrix")

    def systematics(self):
        """``systematics_vs_z``: systematics coefficients at their node redshifts."""
        families = {f: z for f, z in self.syst_znodes.items() if self.samples.family(f)}
        if not families:
            self.log("systematics_vs_z skipped: no systematics with redshift nodes")
            return []
        fig = histories.plot_parameters_vs_z(self.samples, families, best_fit=self.best_fit,
                                             fontsize=self.fontsize)
        return self.save(fig, "systematics_vs_z")

    def igm_histories(self, n_z=60, include_dr1=None):
        """``igm_histories``: mean flux, T0, gamma, k_F and, when sampled, the filtering scale against redshift.

        Mocks and forecasts (``truth`` set) are compared with the truth only;
        observational data with DESI DR1 (``include_dr1``, default True
        without a truth) and the literature.
        """
        if self.igm is None:
            self.log("igm_histories skipped: no IGM model given")
            return []
        z = np.linspace(*self.z_range, n_z)
        bands = histories.igm_histories(self.igm, self.draws.columns(), z)
        best = None
        if self.best_fit is not None:
            best = histories.igm_histories(self.igm, {k: [v] for k, v in self.best_fit.items()}, z)
        if include_dr1 is None:
            include_dr1 = self.truth is None
        dr1 = None
        if include_dr1:
            try:
                dr1 = histories.load_dr1_igm(self.dkms_diMpc)
            except ImportError as error:
                self.log(f"igm_histories: DESI DR1 IGM not shown ({error})")
        quantities = ("mF", "T0", "gamma", "kF_kms") + tuple(n for n in ("kF_filt_kms", "u0_eV_per_mp") if n in bands)
        fig = histories.plot_igm_histories(bands, z, best_fit=best, dr1=dr1, truth=self.truth, quantities=quantities,
                                           literature=self.truth is None,
                                           label=self.samples.label or "This work",
                                           fontsize=self.fontsize, nodes=self.igm_znodes or None)
        return self.save(fig, "igm_histories")

    def _k_grid(self, n_k=300):
        return np.linspace(*self.k_range, n_k)

    def metals(self, z=3.0):
        """``metals_z<z>``: multiplicative (and additive) silicon contamination."""
        if self.contaminants is None or self.igm is None:
            self.log("metals skipped: no contaminant or IGM model given")
            return []
        k = self._k_grid()
        components = cont.metal_contamination(self.contaminants, self.igm, self.draws.columns(), z, k)
        ylabel = {label: r"$C_\mathrm{metal}$" for label in components}
        ylabel["SiII-SiII (additive)"] = r"$P_\mathrm{SiII-SiII}\,[\mathrm{km\,s^{-1}}]$"
        fig = cont.plot_contamination(components, k, ylabel=ylabel, stacked=True,
                                      title=rf"$z={z:g}$", fontsize=self.fontsize)
        return self.save(fig, f"metals_z{z:g}")

    def hcd(self, z=3.0):
        """``hcd_z<z>``: HCD correction by column-density class."""
        if self.contaminants is None:
            self.log("hcd skipped: no contaminant model given")
            return []
        k = self._k_grid()
        components = cont.hcd_contamination(self.contaminants, self.draws.columns(), z, k)
        fig = cont.plot_contamination(components, k, ylabel=r"$C_\mathrm{HCD}$",
                                      title=rf"$z={z:g}$", fontsize=self.fontsize)
        return self.save(fig, f"hcd_z{z:g}")

    def best_fit_p1d(self, entries, chi2, dof, ndata=None, title=None):
        """``best_fit_residuals`` and ``best_fit_p1d``: one row per data set.

        Parameters are those of :func:`cup1d.postprocessing.posterior.p1d.plot_best_fit`.
        """
        paths = []
        for residuals, name in ((True, "best_fit_residuals"), (False, "best_fit_p1d")):
            fig = plot_best_fit(entries, chi2, dof, ndata=ndata, residuals=residuals, title=title)
            paths += self.save(fig, name)
        return paths

    def best_fit_minimizer(self):
        """``best_fit_p1d`` and ``best_fit_residuals`` of the minimizer's best fit.

        Uses ``fitter.mle_cube`` (the minimizer result the chain started from);
        needs ``fitter`` (given by :meth:`from_analysis`). As a check for a
        missed minimum, the highest-ln P sample of ``emcee_chain.h5`` is
        compared with it and a warning is logged if its chi2 is lower. Skipped
        with analytic marginalization.
        """
        if self.fitter is None or getattr(self.fitter, "mle_cube", None) is None:
            self.log("best_fit_minimizer skipped: no fitter with a minimizer result")
            return []
        if getattr(self.fitter.like, "marg_names", None):
            # the prediction needs the conditional best fit of the marginalized coefficients, which only the
            # compiled likelihood computes: no best-fit figures with analytic marginalization
            self.log("best_fit_minimizer skipped: analytic marginalization")
            return []
        from cup1d.postprocessing.p1d import P1DPlotter

        p1d = P1DPlotter(self.fitter.like)
        bins, chi2, dof = p1d.prepare(self.fitter.parameters_from_sampling_point(self.fitter.mle_cube))
        path = Path(self.fitter.save_directory) / "emcee_chain.h5"
        if path.is_file():
            import emcee

            try:
                backend = emcee.backends.HDFBackend(str(path), read_only=True)
                log_prob = backend.get_log_prob()
                step, walker = np.unravel_index(np.nanargmax(log_prob), log_prob.shape)
                cube = backend.get_chain()[step, walker]
            except OSError as error:  # e.g. a chain another job is still writing
                self.log(f"best_fit_minimizer: chain check skipped, cannot read {path}: {error}")
            else:
                sample = self.fitter.parameters_from_sampling_point(cube)
                chi2_chain = P1DPlotter(self.fitter.like).prepare(sample)[1]
                if chi2_chain < chi2 - 0.1:
                    self.log(f"WARNING: the chain's highest-ln P sample (step {step}) has chi2 "
                             f"{chi2_chain:.2f} < minimizer {chi2:.2f}: the minimizer missed the minimum")
        return self.best_fit_p1d(bins, chi2, dof, ndata=p1d.ndata, title="best fit (minimizer)")

    def _chain_folder(self):
        if self.fitter is not None and getattr(self.fitter, "save_directory", None):
            return Path(self.fitter.save_directory)
        return self.out

    def arinyo_histories(self, split=None, name="arinyo_histories"):
        """``arinyo_histories``: Arinyo coefficients and beta against z, with the training range.

        Derived (``forest_mpg_gp``, GP mean per sample) or fitted (``arinyo_direct``)
        coefficients from ``derived.npz``, at the data redshifts and at z = 2.33.
        Skipped for chains without Arinyo coefficients (LaCE) or without
        ``derived.npz``; chains saved before 2026-12-18 need
        :func:`cup1d.inference.derived.recompute_derived` first for beta and z = 2.33.

        Parameters
        ----------
        split : tuple, optional
            ``(parameter, threshold)``: draw the samples below and above the
            threshold of a free parameter separately (e.g. ``("gamma_1", 1.05)``,
            the two IGM branches of the DR1+hires forest_mpg chain).
        """
        from cup1d.inference.derived import arinyo_samples, load_derived
        from cup1d.postprocessing.posterior import arinyo

        folder = self._chain_folder()
        derived = load_derived(str(folder))
        samples = None if derived is None else arinyo_samples(derived)
        if samples is None:
            self.log("arinyo_histories skipped: no Arinyo coefficients in derived.npz")
            return None
        ref = arinyo_samples(derived, reference=True)
        groups = [("posterior", "C0", None)]
        if split is not None:
            parameter, threshold = split
            if self.fitter is None or parameter not in self.fitter.like.free_param_names:
                raise ValueError(f"cannot split on {parameter}: not a free parameter of the chain")
            chain = np.load(folder / "chain.npy", mmap_mode="r")
            index = list(self.fitter.like.free_param_names).index(parameter)
            values = np.asarray(self.fitter.value_from_cube(parameter, np.asarray(chain[..., index])))
            low = values < threshold
            if low.shape != samples["bias"].shape[:-1]:
                raise ValueError("chain.npy and derived.npz have different shapes")
            groups = [(f"{parameter} < {threshold:g} ({100 * low.mean():.0f}%)", "C3", low),
                      (f"{parameter} > {threshold:g} ({100 * (1 - low.mean()):.0f}%)", "C0", ~low)]
        posteriors = [{"label": label, "color": color, "bands": arinyo.arinyo_bands(samples, mask),
                       "bands_ref": None if ref is None else arinyo.arinyo_bands(ref, mask)}
                      for label, color, mask in groups]
        fig = arinyo.plot_arinyo_histories(posteriors, training=arinyo.load_training_arinyo(),
                                           fontsize=self.fontsize - 2)
        return self.save(fig, name)

    # ----- everything -----------------------------------------------------------

    FIGURES = ("star_posterior", "star_literature", "parameters_vs_star", "parameters_vs_star_raw", "correlation",
               "systematics", "igm_histories", "arinyo_histories", "metals", "hcd", "best_fit_minimizer")

    def plot_all(self, skip=()):
        """Write every figure of :attr:`FIGURES` not in ``skip``.

        A figure that fails is reported with its traceback and the others are
        still written.

        Returns
        -------
        dict
            Figure method name to written paths, or to the error message.
        """
        out = {}
        for name in self.FIGURES:
            if name in skip:
                continue
            try:
                out[name] = getattr(self, name)()
            except Exception as error:  # keep going: one figure should not stop the others
                self.log(f"{name} failed: {error!r}\n{traceback.format_exc()}")
                plt.close("all")
                out[name] = repr(error)
        return out
