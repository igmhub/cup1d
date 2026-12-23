"""Redshift histories: IGM parameters and systematics against redshift."""

import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from cup1d.postprocessing.labels import IGM_LABELS, RESOLUTION_LABEL, Z_LABEL
from cup1d.postprocessing.style import styled

# IGM history family -> sub-model of cup1d's IGM class
_IGM_MODELS = {"tau_eff": "F_model", "sigT_kms": "T_model", "gamma": "T_model", "kF_kms": "P_model"}
# sampled filtering scale (forest_mpg7a): a coefficient of the pressure model when present
_FILTERING = (("kF_filt_kms", "P_model"), ("u0_eV_per_mp", "P_model"))  # the latter: forest_mpg7p_u0

def _family_history(igm, family, z, columns):
    """Physical history of one family for columnar parameter samples, shape (n, nz)."""
    model = igm.models[_IGM_MODELS[family]]
    return model.get_value(family, z, columns) * model.fid_interp[family](z)[None, :]


def igm_histories(igm, columns, z):
    """Evaluate IGM histories for many parameter points at once.

    Parameters
    ----------
    igm : object
        cup1d IGM model (``cup1d.models.igm.IGM`` or lya_interface's copy),
        with ``F_model``, ``T_model`` and ``P_model`` histories.
    columns : mapping
        Native coefficient name to an array of shape ``(n,)``, e.g.
        ``samples.columns()`` or ``{name: [value]}`` for a single point.
        Coefficients absent from it keep the model's stored values.
    z : array_like
        Redshifts.

    Returns
    -------
    dict
        ``tau_eff``, ``mF``, ``sigT_kms`` (km/s), ``T0`` (in 10^4 K),
        ``gamma`` and ``kF_kms`` (s/km), each with shape ``(n, nz)``; also ``kF_filt_kms`` (s/km) when the
        model samples the filtering scale.
    """
    from lace.cosmo import thermal_broadening

    z = np.atleast_1d(np.asarray(z, dtype=float))
    columns = {name: np.atleast_1d(np.asarray(value, dtype=float)) for name, value in columns.items()}
    out = {family: _family_history(igm, family, z, columns) for family in _IGM_MODELS}
    for family, name in _FILTERING:
        model = igm.models.get(name)
        if model is not None and family in getattr(model, "list_coeffs", []):
            out[family] = model.get_value(family, z, columns) * model.fid_interp[family](z)[None, :]
    out["mF"] = np.exp(-out["tau_eff"])
    out["T0"] = thermal_broadening.T0_from_broadening_kms(out["sigT_kms"]) / 1e4
    return out


# DESI DR1 IGM redshifts that are not P1D measurements: z = 2.33 is the
# effective redshift of the 3D analysis, unrelated to the P1D histories.
DR1_IGM_DROP_Z = (2.33,)


def load_dr1_igm(dkms_diMpc=None, drop_z=DR1_IGM_DROP_Z):
    """Return the DESI DR1 P1D IGM posterior (Chaves-Montero+26).

    Read from ``<cup1d>/data/dr1_igm.npz`` (written by
    ``scripts/data/save_dr1_igm.py``), in velocity units, with every quantity.
    Without that file, taken from ForestFlow and converted with ``dkms_diMpc``.

    Parameters
    ----------
    dkms_diMpc : callable, optional
        ``H(z)/(1+z)`` in km/s/Mpc; only used without the stored file, to
        convert ForestFlow's comoving ``sigT_Mpc`` and ``kF_Mpc`` (without it
        only the mean flux and gamma are returned).
    drop_z : sequence of float, default=(2.33,)
        Redshifts removed (the 3D-analysis point is not a P1D measurement).

    Returns
    -------
    dict
        ``z`` (shape ``(nz,)``) and samples of shape ``(1000, nz)`` of ``mF``,
        ``gamma`` and (stored file, or with ``dkms_diMpc``) ``tau_eff``,
        ``sigT_kms``, ``T0`` (10^4 K) and ``kF_kms``.

    Notes
    -----
    These are the samples behind ForestFlow's IGM priors
    (``forestflow.priors.get_IGM_priors``). The conversion to velocity units
    uses one fiducial cosmology (stored as ``cosmo_label`` in the file), not
    the cosmology of every DR1 sample, an approximation well below the errors.
    """
    from cup1d.utils.utils import get_path_repo

    path = os.path.join(get_path_repo("cup1d"), "data", "dr1_igm.npz")
    if os.path.isfile(path):
        with np.load(path) as stored:
            out = {name: stored[name] for name in stored.files if name != "cosmo_label"}
        return _drop_redshifts(out, drop_z)

    from forestflow.priors import get_IGM_priors
    from lace.cosmo import thermal_broadening

    _, raw = get_IGM_priors(3.0, return_all=True)
    out = {"z": np.asarray(raw["zs"], dtype=float), "mF": raw["mF"], "gamma": raw["gamma"]}
    if dkms_diMpc is not None:
        M = np.array([dkms_diMpc(z) for z in out["z"]])
        out["tau_eff"] = -np.log(np.asarray(raw["mF"]))
        out["sigT_kms"] = raw["sigT_Mpc"] * M[None, :]
        out["T0"] = thermal_broadening.T0_from_broadening_kms(out["sigT_kms"]) / 1e4
        out["kF_kms"] = raw["kF_Mpc"] / M[None, :]
    return _drop_redshifts(out, drop_z)


def _drop_redshifts(dr1, drop_z):
    """Remove the columns of ``dr1`` (``z`` and ``(n, nz)`` samples) at ``drop_z``."""
    keep = ~np.isin(np.round(dr1["z"], 3), np.round(np.asarray(drop_z, dtype=float), 3))
    return {name: (values[keep] if name == "z" else values[:, keep]) for name, values in dr1.items()}


def mock_igm_truth(data):
    """IGM truth of a synthetic data set, for :func:`draw_truth`.

    Simulation mocks: the per-snapshot simulation values of
    ``data.testing_data`` at every available redshift (``mF``, ``gamma``,
    ``sigT_Mpc`` and ``kF_Mpc``, converted to km/s with the snapshot's
    ``dkms_diMpc``; ``T0`` from ``sigT_kms``). Forecasts (no simulation
    snapshots): the true IGM histories ``data.truth["igm"]`` at the data
    redshifts.

    Returns
    -------
    (dict or None, list of str)
        ``{"z": ..., quantity: ...}`` with NaN where a value is missing, and
        the messages about missing quantities; ``(None, [])`` for
        observational data.
    """
    from lace.cosmo import thermal_broadening

    notes = []
    snapshots = getattr(data, "testing_data", None)
    if snapshots:
        def column(key):
            return np.array([float(s.get(key, np.nan)) if s.get(key) is not None else np.nan
                             for s in snapshots])

        z = column("z")
        M = column("dkms_diMpc")
        truth = {"z": z, "mF": column("mF"), "gamma": column("gamma"),
                 "sigT_kms": column("sigT_Mpc") * M, "kF_kms": column("kF_Mpc") / M}
        if any(s.get("kF_filt_Mpc") is not None for s in snapshots):
            truth["kF_filt_kms"] = column("kF_filt_Mpc") / M
        else:
            kfilt = _filtering_truth(snapshots[0].get("sim_label"), z)
            if kfilt is not None:
                truth["kF_filt_kms"] = kfilt / M
        u0 = _heating_truth(snapshots[0].get("sim_label"), z)
        if u0 is not None:
            truth["u0_eV_per_mp"] = u0
        source = "simulation snapshots"
    else:
        igm = (getattr(data, "truth", None) or {}).get("igm")
        if not igm:
            return None, []
        truth = {"z": np.asarray(igm["z"], dtype=float)}
        if "tau_eff" in igm:
            truth["mF"] = np.exp(-np.asarray(igm["tau_eff"], dtype=float))
        for key in ("gamma", "sigT_kms", "kF_kms", "kF_filt_kms", "u0_eV_per_mp"):
            if key in igm:
                truth[key] = np.asarray(igm[key], dtype=float)
        source = "true IGM histories"
    if "mF" in truth:
        truth["tau_eff"] = -np.log(truth["mF"])
    if "sigT_kms" in truth:
        with np.errstate(invalid="ignore"):
            truth["T0"] = thermal_broadening.T0_from_broadening_kms(truth["sigT_kms"]) / 1e4
    for key in ("mF", "T0", "gamma", "kF_kms"):
        values = np.asarray(truth.get(key, np.full(len(truth["z"]), np.nan)), dtype=float)
        bad = ~np.isfinite(values) | (values == 0)
        if bad.all():
            notes.append(f"IGM truth ({source}): {key} not available")
        elif bad.any():
            notes.append(f"IGM truth ({source}): {key} missing at z = "
                         + ", ".join(f"{zz:g}" for zz in truth["z"][bad]))
    return truth, notes


def _heating_truth(sim_label, z):
    """Cumulative photoheating u0 (eV per proton mass) of an MPG simulation at redshifts ``z``, or None."""
    from cup1d.models.igm.model_igm import _thermal_table_histories

    history = {str(sim_label): {"z": np.asarray(z, dtype=float), "kF_Mpc": None}}
    for _, values in _thermal_table_histories(history, "u0_eV_per_mp"):
        return values
    return None


def _filtering_truth(sim_label, z):
    """Filtering scale kF_filt_Mpc of an MPG simulation at redshifts ``z`` (ForestFlow
    ``data/mpg_filtering_histories.npy``, the forest_mpg7a training inputs), or None (other simulations)."""
    import os

    try:
        import forestflow
    except ImportError:
        return None
    path = os.path.join(os.path.dirname(forestflow.__path__[0]), "data", "mpg_filtering_histories.npy")
    if not sim_label or not os.path.exists(path):
        return None
    filt = np.load(path, allow_pickle=True).item()
    if sim_label not in filt:
        return None
    zf, kf = np.asarray(filt[sim_label]["z"], dtype=float), np.asarray(filt[sim_label]["kF_filt_Mpc"], dtype=float)
    order = np.argsort(zf)
    return np.interp(np.asarray(z, dtype=float), zf[order], kf[order], left=np.nan, right=np.nan)


LITERATURE_STYLES = {"Gaikwad+21": ("C1", "--"), "Turner+24": ("C2", "-.")}


def draw_literature_igm(ax, quantity, literature=None, marker=None):
    """Draw the literature IGM measurements of one quantity (Gaikwad+21, Turner+24)."""
    if literature is None:
        from cup1d.postprocessing.literature import literature_igm

        literature = literature_igm()
    for name, data in literature.items():
        if quantity not in data:
            continue
        color, ls = LITERATURE_STYLES.get(name, ("C4", ":"))
        ax.errorbar(data["z"], data[quantity], yerr=data[quantity + "_err"], fmt=ls, marker=marker,
                    ms=4, color=color, alpha=0.75, lw=2, label=name)


def draw_training_cloud(ax, quantity, emulator_igm, label="Training data"):
    """Scatter the IGM histories of the emulator training simulations.

    ``emulator_igm``: ``{simulation: {"z": ..., quantity: ...}}`` (e.g.
    ``theory.emu_igm_all``); entries whose label does not end in a digit
    (averaged or special simulations) and zero values are skipped.
    """
    first = True
    for sim_label, history in emulator_igm.items():
        if not sim_label[-1].isdigit() or quantity not in history:
            continue
        keep = np.asarray(history[quantity]) != 0
        if keep.any():
            ax.scatter(np.asarray(history["z"])[keep], np.asarray(history[quantity])[keep], marker=".",
                       color="C1", alpha=0.75 if first else 0.1, s=10, label=label if first else None)
            first = False


def draw_prior_envelope(ax, quantity, envelope, label="Fiducial"):
    """Fiducial IGM history and the histories at the prior edges (red lines).

    ``envelope``: output of :func:`cup1d.postprocessing.fit.igm.igm_prior_envelope`.
    """
    z = envelope["z"]
    for key, alpha, lw, lab in (("fiducial", 0.5, 1.5, label), ("low", 0.3, 1, None), ("high", 0.3, 1, None)):
        values = np.asarray(envelope[key][quantity]).reshape(-1)
        keep = values != 0
        ax.plot(z[keep], values[keep], "C3-", alpha=alpha, lw=lw, label=lab)


def draw_truth(ax, quantity, truth, label="Truth"):
    """IGM history of a mock's truth (``{"z": ..., quantity: ...}``)."""
    if quantity in truth:
        values = np.asarray(truth[quantity], dtype=float)
        keep = np.isfinite(values) & (values != 0)
        if keep.any():
            ax.plot(np.asarray(truth["z"])[keep], values[keep], "C3:o", alpha=0.8, label=label)


def draw_node_posterior(ax, z, samples, z_nodes, weights=None, n_curves=60, seed=0,
                        color="C0", label=None):
    """Posterior of a node-interpolated history: drawn curves, median, node intervals.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Target axes.
    z : array_like, shape (nz,)
        Redshifts of ``samples``.
    samples : array_like, shape (n, nz)
        Histories of posterior samples.
    z_nodes : array_like
        Redshifts of the parameter nodes; those outside ``z`` are skipped.
    weights : array_like, shape (n,), optional
        Sample weights (resampled to unit weights).
    n_curves : int, default=60
        Number of drawn histories.
    seed : int, default=0
        Seed of the draws.
    color : str, default="C0"
        Colour.
    label : str, optional
        Legend label (of the node error bars).
    """
    z = np.asarray(z, dtype=float)
    samples = np.asarray(samples, dtype=float)
    rng = np.random.default_rng(seed)
    if weights is not None:
        w = np.asarray(weights, dtype=float)
        samples = samples[rng.choice(len(samples), size=len(samples), p=w / w.sum())]
    pick = rng.choice(len(samples), size=min(n_curves, len(samples)), replace=False)
    for row in samples[pick]:
        ax.plot(z, row, color=color, alpha=0.12, lw=0.8)
    ax.plot(z, np.median(samples, axis=0), color=color, lw=2)
    z_nodes = np.asarray(z_nodes, dtype=float)
    z_nodes = z_nodes[(z_nodes >= z.min() - 1e-9) & (z_nodes <= z.max() + 1e-9)]
    if len(z_nodes) == 0:
        return
    at_nodes = np.stack([np.interp(z_nodes, z, row) for row in samples])
    q = np.percentile(at_nodes, [2.5, 16, 50, 84, 97.5], axis=0)
    ax.errorbar(z_nodes, q[2], yerr=[q[2] - q[0], q[4] - q[2]], fmt="none", ecolor=color,
                elinewidth=1.2, alpha=0.5, capsize=3)
    ax.errorbar(z_nodes, q[2], yerr=[q[2] - q[1], q[3] - q[2]], fmt="o", color=color, ms=6,
                elinewidth=2.5, capsize=0, label=label)


def plot_igm_histories(histories, z, weights=None, best_fit=None, dr1=None,
                       quantities=("mF", "T0", "gamma", "kF_kms"), literature=True,
                       label="This work", fontsize=16, layout="grid",
                       levels=((0.16, 0.84), (0.025, 0.975)), best_fit_label="Best fit",
                       best_fit_nodes=None, prior_envelope=None, prior_label="Fiducial",
                       training=None, truth=None, extra=None, ylims=None, title=None,
                       nodes=None, n_curves=60, seed=0):
    """Plot IGM histories: posterior bands and any of the overlays.

    Parameters
    ----------
    histories : mapping, optional
        Output of :func:`igm_histories` for posterior samples, shape ``(n, nz)``
        (``None``: no bands, e.g. for a minimizer result).
    z : array_like
        Redshifts of ``histories`` and ``best_fit``.
    weights : array_like, shape (n,), optional
        Sample weights.
    best_fit : mapping, optional
        Output of :func:`igm_histories` for one point (dotted line).
    dr1 : mapping, optional
        Output of :func:`load_dr1_igm` (median and 68 per cent interval).
    quantities : sequence of str, default=("mF", "T0", "gamma", "kF_kms")
        Panels, keys of :data:`cup1d.postprocessing.labels.IGM_LABELS`.
    literature : bool or mapping, default=True
        Overlay Gaikwad+21 and Turner+24 (or the given
        :func:`cup1d.postprocessing.literature.literature_igm` mapping).
    label : str, default="This work"
        Legend label of the posterior bands.
    fontsize : float, default=16
        Base font size.
    layout : {"grid", "column"}, default="grid"
        Two columns, or one column with a taller first panel (the DR1 paper
        figure of mean flux, temperature and gamma).
    levels : sequence of (float, float)
        Quantile pairs of the bands, innermost first.
    best_fit_label : str, default="Best fit"
        Legend label of ``best_fit``.
    best_fit_nodes : mapping, optional
        ``{quantity: (z_nodes, values)}`` drawn as dots on the best fit.
    prior_envelope : mapping, optional
        Fiducial and prior-edge histories (red lines), from
        :func:`cup1d.postprocessing.fit.igm.igm_prior_envelope`.
    prior_label : str, default="Fiducial"
        Legend label of the fiducial history.
    training : mapping, optional
        Emulator training IGM histories (:func:`draw_training_cloud`).
    truth : mapping, optional
        Truth of a mock (:func:`draw_truth`).
    extra : mapping, optional
        ``{label: {"z": ..., quantity: values}}`` further histories (dashed).
    ylims : mapping, optional
        ``{quantity: (low, high)}``.
    title : str, optional
        Figure title.
    nodes : mapping, optional
        ``{quantity: z_nodes}``. For these quantities the posterior is drawn
        as ``n_curves`` histories drawn from ``histories``, their median, and
        the 68 and 95 per cent intervals at the nodes (error bars), instead
        of bands: between nodes a history is an interpolation of the node
        values, so pointwise bands narrow there although the data do not
        constrain it better.
    n_curves : int, default=60
        Number of drawn histories with ``nodes``.
    seed : int, default=0
        Seed of the drawn histories.

    Returns
    -------
    matplotlib.figure.Figure
    """
    from cup1d.postprocessing.primitives import draw_band
    from cup1d.postprocessing.style import apply_house_style

    apply_house_style()
    z = np.asarray(z)
    if layout == "column":
        ratios = [3] + [1] * (len(quantities) - 1)
        fig, axes = plt.subplots(len(quantities), 1, figsize=(8, 10 * len(quantities) / 3), sharex=True,
                                 squeeze=False, gridspec_kw={"height_ratios": ratios})
        ncols = 1
    else:
        ncols = 2 if len(quantities) > 1 else 1
        nrows = -(-len(quantities) // ncols)
        fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 3.6 * nrows), sharex=True,
                                 squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(quantities):]:
        ax.set_visible(False)
    others = None
    if literature is not False and literature is not None:
        if literature is True:
            from cup1d.postprocessing.literature import literature_igm

            others = literature_igm()
        else:
            others = literature
    if truth is not None:
        # the truth (simulation snapshots) only up to 0.5 above the highest plotted redshift
        keep = np.asarray(truth["z"], dtype=float) <= np.max(z) + 0.5 + 1e-8
        truth = {key: (np.asarray(value)[keep] if np.ndim(value) and len(value) == len(keep) else value)
                 for key, value in truth.items()}
    for ax, quantity in zip(axes, quantities):
        if truth is not None:
            draw_truth(ax, quantity, truth)
        if training is not None:
            draw_training_cloud(ax, quantity, training)
        if histories is not None and nodes is not None and quantity in nodes:
            draw_node_posterior(ax, z, histories[quantity], nodes[quantity], weights=weights,
                                n_curves=n_curves, seed=seed, label=label)
        elif histories is not None:
            draw_band(ax, z, histories[quantity], weights=weights, color="C0", levels=levels,
                      alphas=(0.5, 0.2), label=label)
        if best_fit is not None:
            ax.plot(z, np.asarray(best_fit[quantity])[0], "C0:", lw=3, label=best_fit_label)
            if best_fit_nodes is not None and quantity in best_fit_nodes:
                ax.scatter(*best_fit_nodes[quantity], marker="o", color="C0")
        if dr1 is not None and quantity in dr1:
            low, mid, high = np.percentile(dr1[quantity], [16, 50, 84], axis=0)
            ax.errorbar(dr1["z"], mid, yerr=[mid - low, high - mid], fmt="s", ms=5, color="k",
                        capsize=2, label="DESI DR1 (Chaves-Montero+26)")
        if others is not None:
            draw_literature_igm(ax, quantity, others)
        for i, (name, history) in enumerate((extra or {}).items()):
            if quantity in history:
                ax.plot(history["z"], history[quantity], f"C{5 + i}--", alpha=0.5, lw=3, label=name)
        if prior_envelope is not None:
            draw_prior_envelope(ax, quantity, prior_envelope, label=prior_label)
        ax.set_ylabel(IGM_LABELS[quantity], fontsize=fontsize)
        if quantity == "tau_eff":
            ax.set_yscale("log")
        else:
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4 if layout == "grid" else 3))
        ax.tick_params(labelsize=fontsize - 4)
        z_lo, z_hi = z.min(), z.max()
        if truth is not None:
            z_lo, z_hi = min(z_lo, np.min(truth["z"])), max(z_hi, np.max(truth["z"]))
        ax.set_xlim(z_lo - 0.05, z_hi + 0.05)
        if ylims is not None and quantity in ylims:
            ax.set_ylim(ylims[quantity])
    for ax in axes[max(len(quantities) - ncols, 0):len(quantities)]:
        ax.set_xlabel(Z_LABEL, fontsize=fontsize)
    handles = {}
    for ax in axes[:len(quantities)]:
        for handle, text in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(text, handle)
    axes[0].legend(handles.values(), handles.keys(), fontsize=fontsize - (5 if layout == "grid" else 2),
                   loc="best")
    if title:
        fig.suptitle(title, fontsize=fontsize + 2)
    fig.tight_layout()
    return fig


@styled
def plot_parameters_vs_z(samples, families, best_fit=None, fontsize=16, labels=None):
    """Plot the posterior of redshift-node coefficients against redshift.

    Parameters
    ----------
    samples : PosteriorSamples
        Posterior.
    families : mapping
        History family (e.g. ``"R_coeff"``) to its node redshifts; the
        coefficient ``<family>_<i>`` is plotted at the ``i``-th node.
    best_fit : mapping, optional
        ``{name: value}`` drawn as crosses.
    fontsize : float, default=16
        Base font size.
    labels : mapping, optional
        Family to y-axis label; by default the label of its first
        coefficient without the index (``f_\\mathrm{res}`` for ``R_coeff``).

    Returns
    -------
    matplotlib.figure.Figure
        One panel per family with the median and the 68 and 95 per cent
        intervals at every node, and the flat-prior bounds as dotted lines.
    """
    default_labels = {"R_coeff": RESOLUTION_LABEL}
    families = {family: np.asarray(z) for family, z in families.items() if samples.family(family)}
    if not families:
        raise ValueError("none of the requested families is in the samples")
    fig, axes = plt.subplots(len(families), 1, figsize=(8, 3.5 * len(families)), squeeze=False)
    for ax, (family, znodes) in zip(axes[:, 0], families.items()):
        names = samples.family(family)
        idx = [int(name.rsplit("_", 1)[1]) for name in names]
        z = znodes[idx]
        q = np.array([samples.quantiles(name, [0.025, 0.16, 0.5, 0.84, 0.975]) for name in names]).T
        ax.errorbar(z, q[2], yerr=[q[2] - q[0], q[4] - q[2]], fmt="none", color="C0", alpha=0.35,
                    lw=4, label="95%")
        ax.errorbar(z, q[2], yerr=[q[2] - q[1], q[3] - q[2]], fmt="o", color="C0", capsize=3,
                    label="median, 68%")
        if best_fit is not None:
            ax.plot(z, [best_fit[name] for name in names], "x", color="C3", ms=8, mew=2, label="Best fit")
        bounds = [samples.bounds[name] for name in names if name in samples.bounds]
        if bounds and all(b == bounds[0] for b in bounds):
            for edge in bounds[0]:
                ax.axhline(edge, color="k", ls=":", lw=1)
        ax.axhline(0, color="0.5", lw=0.8)
        ylabel = (labels or {}).get(family, default_labels.get(family, family.replace("_", r"\_")))
        ax.set_ylabel(ylabel, fontsize=fontsize)
        ax.set_xlabel(Z_LABEL, fontsize=fontsize)
        ax.tick_params(labelsize=fontsize - 4)
        spread = q[4].max() - q[0].min()
        ax.set_ylim(q[0].min() - 0.3 * spread, q[4].max() + 0.3 * spread)
        ax.legend(fontsize=fontsize - 5)
    fig.tight_layout()
    return fig
