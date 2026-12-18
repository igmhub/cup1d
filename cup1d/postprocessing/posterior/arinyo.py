"""Arinyo coefficients against redshift: chain posteriors (derived or fitted) and the training range.

The coefficients of a ``forest_mpg_gp`` chain are derived (the GP mean at every
stored sample, ``derived.npz``); those of an ``arinyo_direct`` chain are fitted.
Both are drawn against the Arinyo fits of the training simulations
(``data/arinyo/training_arinyo.json``, written by
``scripts/validation/arinyo_direct/training_arinyo_table.py``), in the layout of
the redshift-evolution figures of the ForestFlow papers
(``forestflow/plots/params_z.py``): one panel per coefficient, plus
``beta = b_eta f / b_delta`` and, at the reference redshift 2.33, a separate
marker (the effective redshift of the DESI Lya BAO).
"""

import matplotlib.pyplot as plt
import numpy as np

from cup1d.models.arinyo import load_training_arinyo, training_arinyo_path  # noqa: F401 (re-export)
from cup1d.postprocessing.style import styled

PANELS = ("bias", "bias_eta", "beta", "q1", "q2", "kvav", "av", "bv", "kp")
LABELS = {
    "bias": r"$b_\delta$", "bias_eta": r"$b_\eta$", "beta": r"$\beta = b_\eta f / b_\delta$",
    "q1": r"$q_1$", "q2": r"$q_2$", "kvav": r"$k_v^{a_v}\ [\mathrm{Mpc}^{-a_v}]$", "av": r"$a_v$",
    "bv": r"$b_v$", "kp": r"$k_p\ [\mathrm{Mpc}^{-1}]$",
}
QUANTILES = (16, 50, 84)


def arinyo_bands(samples, mask=None, quantiles=QUANTILES):
    """Quantiles over samples of every coefficient.

    Parameters
    ----------
    samples : mapping
        ``z`` and coefficient arrays ``(..., n_z)`` (:func:`cup1d.inference.derived.arinyo_samples`).
    mask : ndarray of bool, optional
        Selection with the leading shape of the arrays (e.g. one IGM branch).

    Returns
    -------
    dict
        ``z`` and, per coefficient, ``(len(quantiles), n_z)``.
    """
    out = {"z": np.asarray(samples["z"], dtype=float)}
    for name in PANELS:
        if name not in samples:
            continue
        values = np.asarray(samples[name], dtype=float)
        values = values.reshape(-1, values.shape[-1])
        if mask is not None:
            values = values[np.asarray(mask).reshape(-1)]
        out[name] = np.percentile(values, quantiles, axis=0)
    return out


@styled
def plot_arinyo_histories(posteriors, training=None, fontsize=14, title=None):
    """Arinyo coefficients against redshift.

    Parameters
    ----------
    posteriors : sequence of mapping
        One entry per posterior: ``label``, ``color``, ``bands`` (``arinyo_bands``
        at the data redshifts) and optionally ``bands_ref`` (at ``z_ref``) and
        ``style`` (``"band"``: shaded 68% band and median line, default;
        ``"points"``: median with 68% error bars).
    training : mapping, optional
        :func:`load_training_arinyo`: grey bands (full range and 5-95%) and median.

    Returns
    -------
    matplotlib.figure.Figure
    """
    fig, axes = plt.subplots(3, 3, figsize=(13, 10.5), sharex=True)
    axes = axes.reshape(-1)
    n = max(len(posteriors), 1)
    for ax, name in zip(axes, PANELS):
        if training is not None and name in training:
            zt, t = training["z"], training[name]
            ax.fill_between(zt, t[0], t[4], color="0.88", lw=0, label="training range")
            ax.fill_between(zt, t[1], t[3], color="0.75", lw=0, label="training 5-95%")
            ax.plot(zt, t[2], color="0.45", ls="--", lw=1, label="training median")
        for index, post in enumerate(posteriors):
            bands = post["bands"]
            if name not in bands:
                continue
            z, (lo, mid, hi) = bands["z"], bands[name]
            color = post.get("color", f"C{index}")
            if post.get("style", "band") == "band":
                ax.fill_between(z, lo, hi, color=color, alpha=0.3, lw=0)
                ax.plot(z, mid, color=color, lw=1.8, label=post["label"])
            else:
                shift = 0.025 * (index - (n - 1) / 2)
                ax.errorbar(z + shift, mid, yerr=[mid - lo, hi - mid], color=color, fmt="o", ms=3.5,
                            lw=1.2, capsize=0, label=post["label"])
            ref = post.get("bands_ref")
            if ref is not None and name in ref:
                zr, (rlo, rmid, rhi) = ref["z"], ref[name]
                shift = 0.025 * (index - (n - 1) / 2)
                ax.errorbar(zr + shift, rmid, yerr=[rmid - rlo, rhi - rmid], color=color, fmt="s",
                            mfc="white", ms=5, lw=1.2, capsize=2)
        ax.set_ylabel(LABELS[name], fontsize=fontsize)
        ax.tick_params(labelsize=fontsize - 3)
    for ax in axes[-3:]:
        ax.set_xlabel(r"$z$", fontsize=fontsize)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 5), fontsize=fontsize - 3,
               frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.text(0.99, 0.005, "open squares: z = 2.33 (Lya BAO); bars and bands: 68%", ha="right",
             fontsize=fontsize - 5, color="0.3")
    if title:
        fig.suptitle(title, fontsize=fontsize, y=1.04)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    return fig
