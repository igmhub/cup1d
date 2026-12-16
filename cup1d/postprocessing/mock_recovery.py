"""Posteriors minus truth of the mock chains (Delta2_star, n_star).

The DR1-paper "simulations" figure (``VariationPlotter`` group ``simulations``) with any set of
mock chains: each run's 68/95 per cent contours are drawn relative to its own truth, in absolute
units or in units of a reference width (the forecast sigma), plus a summary of the shifts of the
posterior means.
"""

import os
from dataclasses import dataclass, field

import numpy as np

from cup1d.postprocessing.style import styled

STAR = ("Delta2_star", "n_star")


@dataclass
class RecoveryRun:
    """One mock chain: star samples, truth and contours.

    Attributes
    ----------
    label : str
        Legend label.
    folder : str
        Chain folder (``sampler_results.npy``, ``derived.npz`` or ``blobs.npy``, ``lnprob.npy``; ``line_sigmas.npy``
        when written by ``chain_products``).
    truth : dict
        ``Delta2_star`` and ``n_star`` of the mock.
    samples : ndarray
        ``(n, 2)`` post-burn-in samples of ``Delta2_star``, ``n_star`` (finite rows only), from
        ``emcee_chain.h5`` (or ``blobs.npy`` without it).
    steps_over_tau : float or None
        Convergence of the chain, from ``sampler_diagnostics`` when stored.
    """

    label: str
    folder: str
    truth: dict
    samples: np.ndarray
    steps_over_tau: float | None = None

    @classmethod
    def load(cls, label, folder, steps_per_walker=1000):
        """Read a chain folder.

        Parameters
        ----------
        label : str
            Legend label.
        folder : str or path-like
            Chain folder.
        steps_per_walker : int, default=1000
            Post-burn-in steps per walker read from ``emcee_chain.h5`` (the stored
            ``blobs.npy`` keeps only ~tau/2-thinned steps, a few dozen per walker).

        Returns
        -------
        RecoveryRun
        """
        from cup1d.postprocessing.posterior.samples import PosteriorSamples

        folder = str(folder)
        manifest = np.load(os.path.join(folder, "sampler_results.npy"), allow_pickle=True).item()
        blinding = manifest.get("blinding") or {}
        if any(abs(float(blinding.get(name, 0.0))) > 0 for name in STAR):
            raise ValueError(f"{folder}: blinded run; mock chains are expected unblinded")
        truth = {name: float(manifest["truth"][name]) for name in STAR}
        values = _fine_star_samples(folder, manifest, steps_per_walker)
        if values is None:
            # no emcee_chain.h5: the stored (tau/2-thinned) chain
            star = PosteriorSamples.star_from_cup1d_folder(folder, label=label)
            values = np.column_stack([star.column(name) for name in STAR])
        values = values[np.all(np.isfinite(values), axis=1)]
        diagnostics = manifest.get("sampler_diagnostics") or {}
        steps_over_tau = diagnostics.get("steps_over_tau")
        return cls(label, folder, truth, values,
                   None if steps_over_tau is None else float(steps_over_tau))

    def shifts(self, sigma=None):
        """Posterior mean minus truth, posterior width, and the shift in sigma.

        Parameters
        ----------
        sigma : pair of float, optional
            Reference widths (e.g. the forecast); by default the run's own posterior widths.

        Returns
        -------
        dict
            Per parameter: ``shift`` (mean - truth), ``std``, ``nsigma`` (shift / sigma).
        """
        out = {}
        for i, name in enumerate(STAR):
            mean, std = self.samples[:, i].mean(), self.samples[:, i].std()
            ref = std if sigma is None else sigma[i]
            out[name] = {"shift": mean - self.truth[name], "std": std, "nsigma": (mean - self.truth[name]) / ref}
        return out


@dataclass
class MockRecoveryPlotter:
    """Contours of several mock chains relative to their truths.

    Parameters
    ----------
    runs : list of RecoveryRun
        Mock chains, in legend order.
    sigma : pair of float, optional
        Reference widths of ``Delta2_star`` and ``n_star`` (the forecast); used by the
        ``in_sigma`` options and drawn as a reference ellipse-free box when given.
    reference : RecoveryRun, optional
        A forecast chain drawn in grey behind the mocks (expected size and shape).
    smooth_scale_2D : float, default=0.3
        getdist 2D kernel width, as a fraction of the standard deviation (getdist's automatic
        bandwidth, -1, treats the correlated MCMC samples as independent and under-smooths).

    Examples
    --------
    >>> plotter = MockRecoveryPlotter.from_folders({"mpg_central": folder_a, "mpg_seed": folder_b},
    ...                                            reference=("forecast", folder_f))
    >>> plotter.plot_contours(in_sigma=True)
    >>> plotter.plot_shifts()
    """

    runs: list
    sigma: tuple | None = None
    reference: RecoveryRun | None = None
    missing: list = field(default_factory=list)
    smooth_scale_2D: float = 0.3
    _densities: dict = field(default_factory=dict, repr=False)

    @classmethod
    def from_folders(cls, folders, reference=None, sigma=None, skip_missing=True):
        """Load runs from ``{label: folder}``.

        Parameters
        ----------
        folders : mapping
            Label to chain folder.
        reference : tuple, optional
            ``(label, folder)`` of a forecast chain; its posterior widths become ``sigma``
            unless ``sigma`` is given.
        sigma : pair of float, optional
            Reference widths.
        skip_missing : bool, default=True
            Skip folders without ``sampler_results.npy`` (chains still running), listed in
            :attr:`missing`.

        Returns
        -------
        MockRecoveryPlotter
        """
        runs, missing = [], []
        for label, folder in folders.items():
            if skip_missing and not os.path.isfile(os.path.join(str(folder), "sampler_results.npy")):
                missing.append(label)
                continue
            runs.append(RecoveryRun.load(label, folder))
        ref = RecoveryRun.load(*reference) if reference is not None else None
        if sigma is None and ref is not None:
            sigma = tuple(float(ref.samples[:, i].std()) for i in range(2))
        return cls(runs, sigma, ref, missing)

    def _density(self, run, in_sigma):
        """getdist kernel density of a run, relative to its truth (cached)."""
        key = (run.folder, in_sigma)
        if key not in self._densities:
            from getdist import MCSamples

            scale = np.array([1 / self.sigma[0], 1 / self.sigma[1]]) if in_sigma else np.ones(2)
            values = (run.samples - np.array([run.truth[name] for name in STAR])) * scale
            mc = MCSamples(samples=values, names=list(STAR), label=run.label,
                           settings={"smooth_scale_2D": self.smooth_scale_2D, "fine_bins_2D": 256,
                                     "contours": [0.68, 0.95]})
            self._densities[key] = mc.get2DDensityGridData(0, 1, num_plot_contours=2)
        return self._densities[key]

    def _draw(self, ax, run, color, in_sigma, fill, label):
        """Draw one run's 68 (solid) and 95 (dashed) per cent contours relative to its truth."""
        from matplotlib.colors import to_rgba

        density = self._density(run, in_sigma)
        levels = sorted(density.contours)  # 95 then 68 per cent (increasing density)
        if fill:
            ax.contourf(density.x, density.y, density.P, levels=[levels[0], levels[1], np.inf],
                        colors=[to_rgba(color, 0.12), to_rgba(color, 0.35)])
        cs = ax.contour(density.x, density.y, density.P, levels=levels, colors=[color, color],
                        linestyles=["--", "-"], linewidths=[1.3, 2.2])
        ax.plot([], [], color=color, lw=2.2, label=label)
        xs = [seg[:, 0] for segs in cs.allsegs for seg in segs]
        ys = [seg[:, 1] for segs in cs.allsegs for seg in segs]
        return xs, ys

    @styled
    def plot_contours(self, ax=None, in_sigma=False, fill=None, fontsize=16, legend_columns=None):
        """Posterior contours minus truth of every run.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Target axes.
        in_sigma : bool, default=False
            Axes in units of :attr:`sigma` instead of absolute differences.
        fill : bool, optional
            Fill the contours; by default only with four runs or fewer.
        fontsize : float, default=16
            Base font size.
        legend_columns : int, optional
            Legend columns; by default 1 up to 5 runs, else 2.

        Returns
        -------
        matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        if in_sigma and self.sigma is None:
            raise ValueError("in_sigma needs sigma or a reference chain")
        if ax is None:
            _, ax = plt.subplots(figsize=(8, 6.5))
        fill = len(self.runs) <= 4 if fill is None else fill
        colors = plt.get_cmap("tab10" if len(self.runs) <= 10 else "tab20").colors
        if self.reference is not None:
            self._draw(ax, self.reference, "0.55", in_sigma, True, self.reference.label)
        xs, ys = [], []
        for i, run in enumerate(self.runs):
            x, y = self._draw(ax, run, colors[i % len(colors)], in_sigma, fill, run.label)
            xs += x
            ys += y
        ax.axhline(0, color="k", ls=":", lw=1)
        ax.axvline(0, color="k", ls=":", lw=1)
        if xs:
            lim = [max(abs(np.concatenate(v)).max() for v in (xs,)) * 1.08,
                   max(abs(np.concatenate(v)).max() for v in (ys,)) * 1.08]
            ax.set_xlim(-lim[0], lim[0])
            ax.set_ylim(-lim[1], lim[1])
        unit = r"\ [\sigma]" if in_sigma else ""
        ax.set_xlabel(r"$\Delta^2_\star - \Delta^2_{\star,\rm true}" + unit + "$", fontsize=fontsize + 2)
        ax.set_ylabel(r"$n_\star - n_{\star,\rm true}" + unit + "$", fontsize=fontsize + 2)
        ax.tick_params(labelsize=fontsize - 2)
        ncol = legend_columns or (1 if len(self.runs) <= 5 else 2)
        ax.legend(fontsize=fontsize - 5, frameon=False, ncol=ncol, loc="upper right")
        return ax

    @styled
    def plot_shifts(self, axes=None, fontsize=14):
        """Posterior mean minus truth of each run, with its 1 sigma, in units of the reference sigma.

        Parameters
        ----------
        axes : pair of matplotlib.axes.Axes, optional
            One axis per parameter.
        fontsize : float, default=14
            Base font size.

        Returns
        -------
        sequence of matplotlib.axes.Axes
        """
        import matplotlib.pyplot as plt

        if self.sigma is None:
            raise ValueError("plot_shifts needs sigma or a reference chain")
        n = len(self.runs)
        if axes is None:
            _, axes = plt.subplots(1, 2, figsize=(9, 0.45 * n + 1.6), sharey=True)
        y = np.arange(n)[::-1]
        for k, (ax, name) in enumerate(zip(axes, STAR)):
            ax.axvspan(-1, 1, color="0.9")
            ax.axvline(0, color="k", lw=1)
            for yy, run in zip(y, self.runs):
                s = run.shifts(self.sigma)[name]
                color = "C0" if abs(s["nsigma"]) < 1 else ("C1" if abs(s["nsigma"]) < 2 else "C3")
                ax.errorbar(s["nsigma"], yy, xerr=s["std"] / self.sigma[k], fmt="o", color=color, capsize=3)
            ax.set_xlabel(("$\\Delta^2_\\star$" if k == 0 else "$n_\\star$") + " (mean $-$ truth) [$\\sigma$]",
                          fontsize=fontsize)
            ax.tick_params(labelsize=fontsize - 2)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels([run.label for run in self.runs], fontsize=fontsize - 2)
        return axes

    def table(self):
        """Rows of shifts for every run (and the reference).

        Returns
        -------
        list of dict
            ``label``, per parameter ``shift``, ``std``, ``nsigma`` (in the reference sigma when
            set, else the run's own), and ``steps_over_tau``.
        """
        rows = []
        for run in ([self.reference] if self.reference is not None else []) + self.runs:
            row = {"label": run.label, "steps_over_tau": run.steps_over_tau, "n_samples": len(run.samples)}
            for name, s in run.shifts(self.sigma).items():
                row.update({f"{name}_{key}": value for key, value in s.items()})
            rows.append(row)
        return rows



def _fine_star_samples(folder, manifest, steps_per_walker):
    """Delta2_star, n_star from ``emcee_chain.h5`` after the burn-in (chains before 2026-12-15), or None.

    Chains with ``derived.npz`` keep ~1500 steps per walker already, and their h5 has no blobs:
    None (the stored samples are used).
    """
    path = os.path.join(folder, "emcee_chain.h5")
    if not os.path.isfile(path) or os.path.isfile(os.path.join(folder, "derived.npz")):
        return None
    import emcee

    from cup1d.utils.various_dicts import get_blob_value

    backend = emcee.backends.HDFBackend(path, read_only=True)
    burn = int(manifest.get("chain_burn_in") or 0)
    thin = max(1, (backend.iteration - burn) // int(steps_per_walker))
    blobs = backend.get_blobs(discard=burn, thin=thin)
    if blobs is None:
        return None
    names = list(manifest.get("blob_names") or [])
    columns = [np.asarray(blobs[..., names.index(name)] if blobs.dtype.names is None and names
                          else get_blob_value(blobs, name)).reshape(-1) for name in STAR]
    return np.column_stack(columns)

