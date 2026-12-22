"""Redshift histories of the eight Arinyo coefficients (``emulator_label: arinyo_direct``).

The Arinyo P3D model (ForestFlow's :func:`forestflow.model.arinyo.arinyo_p3d_terms`)

    P3D = (bias + bias_eta f mu^2)^2 P_lin(k) D_NL(k, mu; q1, q2, kvav, av, bv, kp)

is fitted to the P1D with its coefficients as free redshift histories instead of
the GP mapping of ``forest_mpg_gp``. Each coefficient is a
:class:`~cup1d.models.history.CoefficientHistories` family (YAML ``fid_arinyo``):

- ``<c>_ztype: pivot``: polynomial in ``ln((1+z)/(1+z_0))`` (``n_<c>`` terms);
  with ``<c>_otype: exp`` and two terms, a power law
  ``|c| = exp(c_0) ((1+z)/(1+z_0))^c_1``;
- ``<c>_ztype: interp_lin``: linear interpolation between ``n_<c>`` redshift
  nodes (geometric between ``z_min`` and ``z_max``), of ``c`` (``otype: const``)
  or ``ln|c|`` (``otype: exp``).

``bias`` and ``bias_eta`` are negative (ForestFlow's convention): with
``otype: exp`` (or ``square``/``exp_soft``) the history models ``|c|`` and the
sign is restored by :meth:`ArinyoHistories.get_arinyo`; with ``otype: const``
the history is ``c`` itself.

The defaults (``cm2026_defaults.yaml``) give very wide explicit flat priors
for every coefficient (user decision 2026-12-18). Otherwise fiducial values and
flat priors come from the Arinyo fits of the training simulations
(``data/arinyo/training_arinyo.json``) unless ``fid_arinyo`` gives them: fiducial = the training median (per-curve power-law medians for
pivot/exp families, the median at each node for interpolated ones); flat
prior = the training range over ``[z_min, z_max]`` (power-law amplitudes and
slopes for pivot/exp families) widened by ``prior_width_factor`` about its
centre, so the fit can leave the training range and show it. ``q1`` is kept
non-negative.
"""

import json
from pathlib import Path

import numpy as np

from cup1d.emulator.arinyo_direct import ARINYO_LABELS
from cup1d.models.history import DEFAULT_PIVOT_Z, CoefficientHistories
from cup1d.utils.utils import split_string

# coefficients that are negative in ForestFlow's convention
NEGATIVE = ("bias", "bias_eta")
# coefficients whose prior is kept >= 0 with otype const
NON_NEGATIVE = ("q1", "kvav", "av", "bv", "kp")
LOG_OTYPES = ("exp", "exp_soft")


def training_arinyo_path():
    """``data/arinyo/training_arinyo.json`` of the cup1d checkout."""
    from cup1d.utils.utils import get_path_repo

    return Path(get_path_repo("cup1d")) / "data" / "arinyo" / "training_arinyo.json"


def load_training_arinyo(path=None):
    """Arinyo coefficients of the forest_mpg_gp training simulations.

    Returns
    -------
    dict
        ``z`` (snapshot redshifts), ``power_law`` (per-curve power-law ranges)
        and, per coefficient (and ``beta``, ``mF``), ``(5, n_z)``: min, 5, 50,
        95 percentiles and max over the 150 training curves.
    """
    table = json.loads(Path(path or training_arinyo_path()).read_text())
    out = {"z": np.asarray(table["z"], dtype=float), "power_law": table.get("power_law", {})}
    for name, values in table["per_z"].items():
        out[name] = np.asarray(values, dtype=float)
    return out


def _widen(lo, hi, factor):
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo) * factor
    return [float(centre - half), float(centre + half)]


class ArinyoHistories(CoefficientHistories):
    """The eight Arinyo coefficients as redshift histories.

    Parameters
    ----------
    free_param_names : sequence of str
        Free parameters; ``<c>_<i>`` names select the free coefficients.
    pars_arinyo : mapping
        The ``fid_arinyo`` section: ``z_0``, ``prior_width_factor``,
        ``n_<c>``, ``<c>_ztype``, ``<c>_otype``, ``<c>_znodes``, optional
        ``flat_priors`` / ``fiducial_values`` (``{c: ...}`` overriding the
        training-derived ones, in the layout of the other model sections:
        pivot ``[[min, max] of the higher orders, [min, max] of the
        constant]``; nodes ``[[min, max]]``) and ``z_range`` (redshifts of
        the training range used for the priors, default 2.2-4.2).
    training : mapping, optional
        Training summary (:func:`cup1d.postprocessing.posterior.arinyo.load_training_arinyo`).
    """

    def __init__(self, free_param_names=None, pars_arinyo=None, training=None):
        pars = dict(pars_arinyo or {})
        free = list(free_param_names or [])
        if training is None:
            training = load_training_arinyo()
        self.training = training
        self.list_coeffs = list(ARINYO_LABELS)
        self.z_0 = float(pars.get("z_0", DEFAULT_PIVOT_Z))
        self.prior_width_factor = float(pars.get("prior_width_factor", 2.0))
        z_range = pars.get("z_range") or (2.2, 4.2)
        self.z_range = (float(z_range[0]), float(z_range[1]))
        self.prop_coeffs = {}
        for name in self.list_coeffs:
            self.prop_coeffs[name + "_ztype"] = pars.get(name + "_ztype", "interp_lin")
            self.prop_coeffs[name + "_otype"] = pars.get(name + "_otype", "const")
            if name + "_znodes" in pars:
                self.prop_coeffs[name + "_znodes"] = np.atleast_1d(np.asarray(pars[name + "_znodes"], dtype=float))
        for parameter in free:
            family = split_string(parameter)[0]
            if family in self.list_coeffs and self.prop_coeffs[family + "_ztype"] != "pivot" \
                    and family + "_znodes" not in self.prop_coeffs:
                raise ValueError(f"fid_arinyo: {family}_znodes missing for a free interpolated history")
        explicit_priors = {} if pars.get("use_training_priors") else (pars.get("flat_priors") or {})
        explicit_fid = pars.get("fiducial_values") or {}
        self.flat_priors, self.fid_vals = {}, {}
        n_free = {name: len([p for p in free if split_string(p)[0] == name]) for name in self.list_coeffs}
        for name in self.list_coeffs:
            fid, prior = self._training_reference(name, max(n_free[name], 1))
            self.fid_vals[name] = explicit_fid.get(name, fid)
            self.flat_priors[name] = explicit_priors.get(name, prior)
        self.Gauss_priors = None
        self.coeffs = {}
        self.set_coefficients(free)
        self.set_params()

    def set_coefficients(self, free_param_names):
        """As the base class; higher orders (beyond the slope) of pivot families start at 0."""
        super().set_coefficients(free_param_names)
        for name in self.list_coeffs:
            if self.prop_coeffs[name + "_ztype"] == "pivot" and len(self.coeffs[name]) > 2:
                for index in range(len(self.coeffs[name]) - 2):
                    self.coeffs[name][index] = 0.0

    # ------------------------------------------------------------ references
    def _log(self, name):
        return self.prop_coeffs[name + "_otype"] in LOG_OTYPES

    def _range_values(self, name, quantile):
        """Training quantile row of ``name`` (in the sampled space) on a fine grid of ``z_range``."""
        z = np.linspace(*self.z_range, 41)
        index = {"min": 0, "p5": 1, "p50": 2, "p95": 3, "max": 4}[quantile]
        values = np.interp(z, self.training["z"], self.training[name][index])
        return z, (np.log(np.abs(values)) if self._log(name) else values)

    def _training_reference(self, name, n_coeff):
        """Fiducial coefficients and flat priors of ``name`` from the training simulations."""
        ztype, factor = self.prop_coeffs[name + "_ztype"], self.prior_width_factor
        log = self._log(name)
        if self.prop_coeffs[name + "_otype"] == "square":
            raise ValueError(f"fid_arinyo: otype square is not supported for {name}")
        lo = min(self._range_values(name, "min")[1].min(), self._range_values(name, "max")[1].min())
        hi = max(self._range_values(name, "min")[1].max(), self._range_values(name, "max")[1].max())
        amplitude = _widen(lo, hi, factor)
        if ztype == "pivot":
            power = self.training["power_law"].get(name)
            if log and power is not None and abs(self.z_0 - 3.0) < 1e-8:
                # per-curve power laws: amplitude ln|c(z_0)| and slope
                amplitude = _widen(power["ln_amp"][0], power["ln_amp"][2], factor)
                slope = _widen(power["slope"][0], power["slope"][2], factor)
                fiducial = [power["slope"][1], power["ln_amp"][1]]
            else:
                z, mid = self._range_values(name, "p50")
                x = np.log((1 + z) / (1 + self.z_0))
                fit_slope, fit_amp = np.polyfit(x, mid, 1)
                width = (hi - lo) / np.ptp(x)
                slope = [float(fit_slope - factor * width), float(fit_slope + factor * width)]
                fiducial = [float(fit_slope), float(fit_amp)]
            if n_coeff == 1:
                fiducial = [0.0, float(np.interp(self.z_0, *self._range_values(name, "p50")))]
            priors = [slope, amplitude]
        else:
            nodes = self.prop_coeffs.get(name + "_znodes", np.asarray([self.z_0]))
            z, mid = self._range_values(name, "p50")
            fiducial = [float(v) for v in np.interp(nodes, z, mid)]
            if len(fiducial) != n_coeff:
                fiducial = [float(np.interp(self.z_0, z, mid))]
            priors = [amplitude]
        if not log and name in NON_NEGATIVE:
            priors[-1][0] = max(priors[-1][0], 0.0)
        return fiducial, priors

    # --------------------------------------------------------------- values
    def get_arinyo(self, name, z, like_params=None):
        """Coefficient ``name`` at ``z`` in ForestFlow's convention (sign restored).

        Shapes as :meth:`~cup1d.models.history.CoefficientHistories.get_value`.
        """
        value = self.get_value(name, z, like_params=like_params)
        return -value if (name in NEGATIVE and self.prop_coeffs[name + "_otype"] != "const") else value

    def sign(self, name):
        """Factor applied to the transformed history of ``name`` (-1 or 1)."""
        return -1.0 if (name in NEGATIVE and self.prop_coeffs[name + "_otype"] != "const") else 1.0
