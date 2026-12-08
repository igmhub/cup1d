"""Posterior of the compressed linear-power parameters Delta2_star and n_star."""

from functools import lru_cache
import os

import matplotlib.lines as mlines
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from scipy.stats import chi2 as chi2_distribution, norm

from cup1d.postprocessing.labels import STAR_LABELS
from cup1d.postprocessing.literature import (  # noqa: F401 - re-exported
    DR1, LITERATURE, gaussian_chi2 as _gaussian_chi2, gaussian_constraint,
)
from cup1d.postprocessing.posterior.samples import STAR_PARAMETERS
from cup1d.postprocessing.style import styled
from cup1d.postprocessing.posterior.stats import (
    density_contours, format_quantiles, marginal_density, padded_range,
)

# Delta chi2 of the 68 and 95 per cent regions of a two-parameter Gaussian
GAUSSIAN_LEVELS = tuple(chi2_distribution.ppf([0.68, 0.95], 2))



def _contourf(ax, x, y, weights, cmap="Blues", color="C0", ranges=None, bins=40, smooth=1.0):
    """Filled 68/95 per cent contours of weighted samples."""
    X, Y, H, thresholds = density_contours(x, y, weights, bins=bins, smooth=smooth, ranges=ranges)
    ax.contourf(X, Y, H, levels=thresholds, cmap=cmap, alpha=0.8)
    ax.contour(X, Y, H, levels=thresholds[:-1], colors=color, linewidths=1.5)


@styled
def plot_star_posterior(samples, fontsize=16, color="C0", truth=None, reference=None):
    """Plot the posterior of Delta2_star and n_star with their marginals.

    Parameters
    ----------
    samples : PosteriorSamples
        Must contain ``Delta2_star`` and ``n_star``.
    fontsize : float, default=16
        Base font size.
    color : str, default="C0"
        Colour of the marginals and contour lines.
    truth : mapping, optional
        ``{"Delta2_star": value, "n_star": value}`` (mocks and forecasts)
        drawn as a red star and dotted lines.
    reference : mapping, optional
        Another posterior drawn as line contours and marginals:
        ``{"Delta2_star": array, "n_star": array, "label": str}`` with
        optional ``"color"`` (default black). It must be on the same footing
        as ``samples`` (both blinded with the same offsets, or both
        unblinded); see :func:`cup1d.postprocessing.literature.dr1_star_reference`.

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    The titles give the median and the 16 and 84 per cent weighted quantiles;
    the contours enclose 68 and 95 per cent of the posterior.
    """
    x, y = (samples.column(name) for name in STAR_PARAMETERS)
    w = samples.weights
    ranges = [padded_range(x, w), padded_range(y, w)]
    if reference is not None:
        ref_values = [np.asarray(reference[name], dtype=float) for name in STAR_PARAMETERS]
        ref_color = reference.get("color", "k")
        # both posteriors inside the axes
        for i, values in enumerate(ref_values):
            lo, hi = padded_range(values)
            ranges[i] = (min(ranges[i][0], lo), max(ranges[i][1], hi))
    if truth is not None:
        # the truth inside the axes
        for i, name in enumerate(STAR_PARAMETERS):
            lo, hi = ranges[i]
            pad = 0.05 * (hi - lo)
            ranges[i] = (min(lo, truth[name] - pad), max(hi, truth[name] + pad))
    fig, axes = plt.subplots(2, 2, figsize=(7, 7), gridspec_kw={"hspace": 0.05, "wspace": 0.05})
    axes[0, 1].set_visible(False)
    for i, (values, name) in enumerate(zip((x, y), STAR_PARAMETERS)):
        ax = axes[i, i]
        if reference is not None:
            centres, density = marginal_density(ref_values[i], value_range=ranges[i])
            ax.plot(centres, density, color=ref_color, lw=1.5, ls="--")
        centres, density = marginal_density(values, w, value_range=ranges[i])
        ax.plot(centres, density, color=color, lw=2)
        for q, ls in zip(samples.quantiles(name), ("--", "-", "--")):
            ax.axvline(q, color=color, ls=ls, lw=1, alpha=0.7)
        ax.set_title(rf"{samples.label_of(name)} $= {format_quantiles(values, w)}$",
                     fontsize=fontsize)
        ax.set_yticks([])
        ax.set_xlim(ranges[i])
        ax.set_ylim(0, 1.1)
    joint = axes[1, 0]
    _contourf(joint, x, y, w, color=color, ranges=ranges)
    if reference is not None:
        X, Y, H, thresholds = density_contours(*ref_values, ranges=ranges)
        joint.contour(X, Y, H, levels=thresholds[:-1], colors=ref_color,
                      linewidths=[1.0, 1.8], linestyles="--")
        handles = [mlines.Line2D([], [], color=color, lw=2, label=samples.label or "This run"),
                   mlines.Line2D([], [], color=ref_color, lw=1.5, ls="--",
                                 label=reference.get("label", "reference"))]
        fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.9, 0.88),
                   fontsize=fontsize - 3, frameon=False)
    joint.set_xlim(ranges[0])
    joint.set_ylim(ranges[1])
    joint.set_xlabel(samples.label_of("Delta2_star"), fontsize=fontsize)
    joint.set_ylabel(samples.label_of("n_star"), fontsize=fontsize)
    axes[1, 1].set_xlabel(samples.label_of("n_star"), fontsize=fontsize)
    axes[0, 0].tick_params(labelbottom=False)
    r = samples.correlation(STAR_PARAMETERS)[0, 1]
    joint.text(0.05, 0.95, rf"$r={r:.2f}$", transform=joint.transAxes, va="top", fontsize=fontsize - 2)
    if truth is not None:
        style = dict(color="C3", ls=":", lw=1.5)
        joint.axvline(truth["Delta2_star"], **style)
        joint.axhline(truth["n_star"], **style)
        joint.plot(truth["Delta2_star"], truth["n_star"], "*", color="C3", ms=12, label="truth")
        axes[0, 0].axvline(truth["Delta2_star"], **style)
        axes[1, 1].axvline(truth["n_star"], **style)
        joint.legend(loc="lower right", fontsize=fontsize - 4, frameon=False)
    for ax in axes.ravel():
        ax.tick_params(labelsize=fontsize - 4)
        # avoid colliding tick labels where the bottom panels meet
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    if samples.label and reference is None:
        fig.suptitle(samples.label, fontsize=fontsize)
    return fig


@styled
def plot_star_literature(samples, literature=tuple(LITERATURE), include_dr1=True,
                         fontsize=16, xlim=(0.23, 0.52), ylim=(-2.39, -2.24), color="C0"):
    """Compare the Delta2_star--n_star posterior with published constraints.

    Parameters
    ----------
    samples : PosteriorSamples
        Must contain ``Delta2_star`` and ``n_star`` without blinding offsets.
    literature : sequence of str, default: every key of :data:`LITERATURE`
        Earlier constraints (SDSS, BOSS, eBOSS), drawn as Gaussians.
    include_dr1 : bool, default=True
        Overlay DESI DR1 (Chaves-Montero+26) as a two-dimensional Gaussian with
        the published means, errors and correlation, not the full posterior.
    fontsize : float, default=16
        Base font size.
    xlim, ylim : tuple of float
        Initial axis ranges (those of the DR1 paper), enlarged to contain the
        95 per cent region of ``samples``.
    color : str, default="C0"
        Colour of this posterior.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If the star parameters of ``samples`` are blinded: a comparison with
        external measurements is only meaningful without blinding offsets.
    """
    if samples.blinded:
        raise ValueError("the star parameters are blinded; unblind them to compare with the literature")
    x, y = (samples.column(name) for name in STAR_PARAMETERS)
    w = samples.weights
    lo, hi = padded_range(x, w, 0.01, 0.99, 0.2)
    xlim = (min(xlim[0], lo), max(xlim[1], hi))
    lo, hi = padded_range(y, w, 0.01, 0.99, 0.2)
    ylim = (min(ylim[0], lo), max(ylim[1], hi))

    fig, axes = plt.subplots(2, 2, figsize=(9, 9), gridspec_kw={"hspace": 0.05, "wspace": 0.05})
    joint, amplitude, slope = axes[1, 0], axes[0, 0], axes[1, 1]
    axes[0, 1].axis("off")
    n_grid, d_grid = np.mgrid[ylim[0]:ylim[1]:300j, xlim[0]:xlim[1]:300j]
    x_grid = np.linspace(*xlim, 500)
    y_grid = np.linspace(*ylim, 500)
    handles = []
    references = [LITERATURE[name] for name in literature]
    if include_dr1:
        references.append(DR1)
    for function_name, label, line_color, ls in references:
        joint.contour(d_grid, n_grid, _gaussian_chi2(function_name, n_grid, d_grid),
                      levels=GAUSSIAN_LEVELS, colors=line_color, linewidths=[2.5, 1.5],
                      linestyles=ls, alpha=0.8)
        summary = gaussian_constraint(function_name)
        pdf = norm.pdf(x_grid, summary["Delta2_star"], summary["Delta2_star_err"])
        amplitude.plot(x_grid, pdf / pdf.max(), color=line_color, ls=ls, lw=2, alpha=0.8)
        pdf = norm.pdf(y_grid, summary["n_star"], summary["n_star_err"])
        slope.plot(y_grid, pdf / pdf.max(), color=line_color, ls=ls, lw=2, alpha=0.8)
        handles.append(mlines.Line2D([], [], color=line_color, ls=ls, lw=2, label=label))

    _contourf(joint, x, y, w, color=color, ranges=[xlim, ylim], bins=60)
    centres, density = marginal_density(x, w, value_range=xlim, bins=120)
    amplitude.plot(centres, density, color=color, lw=3)
    centres, density = marginal_density(y, w, value_range=ylim, bins=120)
    slope.plot(centres, density, color=color, lw=3)
    handles.insert(0, mlines.Line2D([], [], color=color, lw=3, label=samples.label or "This work"))

    joint.set_xlim(xlim)
    joint.set_ylim(ylim)
    amplitude.set_xlim(xlim)
    slope.set_xlim(ylim)
    for ax in (amplitude, slope):
        ax.set_ylim(0, 1.1)
        ax.set_yticks([])
    amplitude.tick_params(labelbottom=False)
    amplitude.set_title(f"{STAR_LABELS['Delta2_star'][:-1]} = {format_quantiles(x, w)}$",
                        fontsize=fontsize)
    slope.set_title(f"{STAR_LABELS['n_star'][:-1]} = {format_quantiles(y, w)}$", fontsize=fontsize)
    joint.set_xlabel(STAR_LABELS["Delta2_star"], fontsize=fontsize)
    joint.set_ylabel(STAR_LABELS["n_star"], fontsize=fontsize)
    slope.set_xlabel(STAR_LABELS["n_star"], fontsize=fontsize)
    for ax in (joint, amplitude, slope):
        ax.tick_params(labelsize=fontsize - 4)
    axes[0, 1].legend(handles=handles, loc="center", fontsize=fontsize - 4, frameon=False)
    return fig


@lru_cache(maxsize=None)
def _fiducial_star_mapping(cosmo_label, z_star, kp_kms):
    """Fiducial As, ns, Delta2_star, n_star and ln(kp/ks) of a cosmology label (one CAMB call)."""
    from lace.cosmo.cosmology import Cosmology

    cosmo = Cosmology(cosmo_label=cosmo_label)
    primordial = cosmo.get_primordial_params()
    star = cosmo.get_linP_kms_params(z_star, kp_kms)
    kp_Mpc = kp_kms * float(np.atleast_1d(cosmo.get_dkms_dMpc(z_star))[0])
    return (float(primordial["As"]), float(primordial["ns"]), float(star["Delta2_star"]),
            float(star["n_star"]), float(np.log(kp_Mpc / cosmo.ks_Mpc)))


def star_prior_regions(folder, n_points=200):
    """Flat priors of a chain in the (unblinded) Delta2_star--n_star plane.

    The flat ``As``--``ns`` prior box of the run (``parameter_bounds`` of
    ``sampler_results.npy``) is mapped through its fiducial cosmology, at fixed
    background and running, the inverse of
    :meth:`cup1d.theory.theory.Theory.set_cosmo_priors`::

        n_star      = n_star_fid + (ns - ns_fid)
        Delta2_star = Delta2_star_fid (As / As_fid) exp[(ns - ns_fid) ln(kp / ks)]

    ``use_star_priors`` bounds, when set, are added as a rectangle.

    Parameters
    ----------
    folder : str or path-like
        Chain folder with ``sampler_results.npy``.
    n_points : int, default=200
        Points per edge of the mapped box.

    Returns
    -------
    list of dict
        ``{"label": str, "polygon": array (n, 2)}`` closed outlines in
        unblinded (Delta2_star, n_star); empty when ``As`` and ``ns`` are not
        both free.

    Notes
    -----
    The fiducial label, ``z_star`` and ``kp_kms`` come from the configuration
    stored in the manifest; manifests written before it was stored use the
    CM2026 defaults. A free ``nrun`` is ignored (fixed at its fiducial value).
    The emulator training hull is not included.
    """
    from cup1d.postprocessing.chains.products import load_parameter_bounds

    _, bounds = load_parameter_bounds(folder)
    if "As" not in bounds or "ns" not in bounds:
        return []
    manifest = os.path.join(folder, "sampler_results.npy")
    config = (np.load(manifest, allow_pickle=True).item().get("config")
              if os.path.isfile(manifest) else None)
    if not config:
        from cup1d.configuration.cm2026 import make_cm2026_defaults

        print(f"{folder}: no configuration stored, prior mapping with the CM2026 defaults")
        config = make_cm2026_defaults()
    As_fid, ns_fid, D2_fid, nstar_fid, ln_kp_ks = _fiducial_star_mapping(
        str(config["fid_cosmo_label"]), float(config["z_star"]), float(config["kp_kms"]))

    (As_lo, As_hi), (ns_lo, ns_hi) = bounds["As"], bounds["ns"]
    t = np.linspace(0, 1, n_points)
    As = np.concatenate([As_lo + (As_hi - As_lo) * t, np.full(n_points, As_hi),
                         As_hi - (As_hi - As_lo) * t, np.full(n_points, As_lo)])
    ns = np.concatenate([np.full(n_points, ns_lo), ns_lo + (ns_hi - ns_lo) * t,
                         np.full(n_points, ns_hi), ns_hi - (ns_hi - ns_lo) * t])
    delta2 = D2_fid * As / As_fid * np.exp((ns - ns_fid) * ln_kp_ks)
    regions = [{"label": "As-ns prior", "polygon": np.column_stack([delta2, nstar_fid + ns - ns_fid])}]

    star_priors = config.get("use_star_priors") or {}
    if any(name in star_priors for name in STAR_PARAMETERS):
        (x_lo, x_hi), (y_lo, y_hi) = (star_priors.get(name, (-np.inf, np.inf)) for name in STAR_PARAMETERS)
        # unbounded sides: the edges of the As-ns box
        x_lo, x_hi = max(x_lo, delta2.min()), min(x_hi, delta2.max())
        y_lo = max(y_lo, regions[0]["polygon"][:, 1].min())
        y_hi = min(y_hi, regions[0]["polygon"][:, 1].max())
        regions.append({"label": "star prior", "polygon": np.array(
            [[x_lo, y_lo], [x_hi, y_lo], [x_hi, y_hi], [x_lo, y_hi], [x_lo, y_lo]])})
    return regions


@styled
def plot_star_comparison(runs, colors=None, fontsize=16, title=None, priors=None):
    """Delta2_star--n_star posteriors of several runs, one colour each.

    Parameters
    ----------
    runs : sequence of PosteriorSamples
        With ``Delta2_star`` and ``n_star``, all on the same footing (blinded
        with the same offsets, or all unblinded); their labels go to the
        legend.
    colors : sequence of str, optional
        One per run (default C0, C1, ...).
    fontsize : float, default=16
        Base font size.
    title : str, optional
        Figure title.
    priors : sequence, optional
        One entry per run: a list of prior regions
        (:func:`star_prior_regions`, same footing as the samples) or None.
        Drawn as dotted outlines in the run's colour, with their extent as
        dotted lines in the marginals; the axes stay set by the posteriors,
        so far-away edges are off the plot.

    Returns
    -------
    matplotlib.figure.Figure

    Notes
    -----
    Line contours enclose 68 (thick) and 95 per cent (thin) of each
    posterior; the marginals are normalized to peak one.
    """
    colors = list(colors) if colors is not None else [f"C{i}" for i in range(len(runs))]
    ranges = []
    for name in STAR_PARAMETERS:
        lows, highs = zip(*(padded_range(run.column(name), run.weights) for run in runs))
        ranges.append((min(lows), max(highs)))
    fig, axes = plt.subplots(2, 2, figsize=(7, 7), gridspec_kw={"hspace": 0.05, "wspace": 0.05})
    axes[0, 1].set_visible(False)
    joint = axes[1, 0]
    handles = []
    for run, color in zip(runs, colors):
        x, y = (run.column(name) for name in STAR_PARAMETERS)
        for i, values in enumerate((x, y)):
            centres, density = marginal_density(values, run.weights, value_range=ranges[i])
            axes[i, i].plot(centres, density, color=color, lw=2)
        X, Y, H, thresholds = density_contours(x, y, run.weights, ranges=ranges)
        joint.contour(X, Y, H, levels=thresholds[:-1], colors=color, linewidths=[1.2, 2.2])
        handles.append(mlines.Line2D([], [], color=color, lw=2, label=run.label))
    drawn = []
    for regions, color in zip(priors or [], colors):
        for region, ls in zip(regions or [], (":", "-.")):
            polygon = np.asarray(region["polygon"])
            # runs sharing a prior: draw it once
            if any(p.shape == polygon.shape and np.allclose(p, polygon) for p in drawn):
                continue
            drawn.append(polygon)
            joint.plot(polygon[:, 0], polygon[:, 1], color=color, ls=ls, lw=1.5)
            for i in range(2):
                for edge in (polygon[:, i].min(), polygon[:, i].max()):
                    axes[i, i].axvline(edge, color=color, ls=ls, lw=1.2)
    if drawn:
        handles.append(mlines.Line2D([], [], color="0.4", ls=":", lw=1.5, label="prior edges"))
    for i, name in enumerate(STAR_PARAMETERS):
        axes[i, i].set_yticks([])
        axes[i, i].set_xlim(ranges[i])
        axes[i, i].set_ylim(0, 1.1)
    joint.set_xlim(ranges[0])
    joint.set_ylim(ranges[1])
    joint.set_xlabel(runs[0].label_of("Delta2_star"), fontsize=fontsize)
    joint.set_ylabel(runs[0].label_of("n_star"), fontsize=fontsize)
    axes[1, 1].set_xlabel(runs[0].label_of("n_star"), fontsize=fontsize)
    axes[0, 0].tick_params(labelbottom=False)
    for ax in axes.ravel():
        ax.tick_params(labelsize=fontsize - 4)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4, prune="both"))
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.9, 0.88),
               fontsize=fontsize - 4, frameon=False)
    if title:
        fig.suptitle(title, fontsize=fontsize)
    return fig


def overlay_gaussian(fig, mean, covariance, nsigma=1, color="C3", label="MLE Gaussian",
                     error_label=None, posterior_label=None):
    """Overlay a Gaussian (e.g. a minimizer's Gauss--Newton errors) on :func:`plot_star_posterior`.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Output of :func:`plot_star_posterior`.
    mean : mapping or array_like
        ``{"Delta2_star": ..., "n_star": ...}`` or the pair of values.
    covariance : array_like, shape (2, 2)
        Covariance of (Delta2_star, n_star), same coordinates as the samples.
    nsigma : float, default=1
        Ellipse in the 1D-interval convention (Delta chi2 = nsigma**2), see
        :func:`cup1d.postprocessing.primitives.gaussian_ellipse`.
    color : str, default="C3"
        Colour.
    label : str, default="MLE Gaussian"
        Legend label of the centre.
    error_label : str, optional
        Legend label of the ellipse (default: ``"<nsigma>$\\sigma$"``).
    posterior_label : str, optional
        Legend entry for the posterior contours (colour C0).

    Returns
    -------
    matplotlib.figure.Figure
        The same figure. With zero errors (e.g. fixed cosmology) only the
        centre is drawn: a marker and vertical lines in the marginals.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    from cup1d.postprocessing.primitives import gaussian_ellipse

    if isinstance(mean, dict):
        mean = [mean[name] for name in STAR_PARAMETERS]
    mean = np.asarray(mean, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    if covariance.shape != (2, 2) or not np.all(np.isfinite(covariance)) or np.any(np.diag(covariance) < 0):
        raise ValueError("covariance must be a finite 2x2 matrix with non-negative variances")
    errors = np.sqrt(np.diag(covariance))
    has_errors = bool(np.all(errors > 0))
    axes = np.asarray(fig.axes).reshape(2, 2)
    joint = axes[1, 0]
    if has_errors:
        gaussian_ellipse(joint, mean, covariance, nsigma=nsigma, facecolor=color, edgecolor=color,
                         alpha=0.3)
    joint.plot(*mean, "X", color=color)
    for index, ax in enumerate((axes[0, 0], axes[1, 1])):
        if has_errors:
            grid = np.linspace(*ax.get_xlim(), 300)
            ax.plot(grid, np.exp(-0.5 * ((grid - mean[index]) / errors[index]) ** 2), color=color)
        else:
            ax.axvline(mean[index], color=color)
    handles = [Line2D([], [], marker="X", color=color, linestyle="", label=label)]
    if has_errors:
        handles.append(Patch(facecolor=color, edgecolor=color, alpha=0.3,
                             label=error_label or f"{nsigma:g}$\\sigma$"))
    legend_axis = axes[0, 1]
    legend_axis.set_visible(True)
    legend_axis.axis("off")
    if posterior_label is not None:
        handles.insert(0, Line2D([], [], color="C0", label=posterior_label))
    legend_axis.legend(handles=handles, loc="center")
    return fig
