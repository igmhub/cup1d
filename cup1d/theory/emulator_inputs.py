"""Emulator inputs from a cosmology and the IGM histories.

The single mapping from sampled parameters to emulator inputs, used by
:meth:`cup1d.theory.theory.Theory.get_emulator_calls` and by the
lya_interface Cobaya theory (whose cosmology comes from Cobaya), for one
parameter point or a batch: compressed
linear power at the emulator pivot, mean flux, gamma, and the thermal and
pressure scales converted from km/s to Mpc with ``M(z) = dkms/dMpc``.
"""

from collections.abc import Mapping

import numpy as np

from cup1d.emulator.arinyo_direct import ARINYO_LABELS
from cup1d.utils.batch import as_columns

LINEAR_POWER_INPUTS = ("Delta2_p", "n_p", "alpha_p")


def emulator_inputs(emu_params, zs, linP_Mpc_params, dkms_diMpc, model_igm, like_params=None):
    """Emulator inputs at every redshift, for one parameter point or a batch.

    Parameters
    ----------
    emu_params : sequence of str
        Emulator input names (``Delta2_p``, ``n_p``, ``alpha_p``, ``mF``,
        ``gamma``, ``sigT_Mpc``, ``kF_Mpc``, ``lambda_P``).
    zs : array_like
        Redshifts.
    linP_Mpc_params : mapping or sequence of mapping
        Compressed linear power at the emulator pivot: ``{name: array}`` with
        shape ``(n_z,)`` or ``(n_batch, n_z)``, or one mapping per redshift
        (``cosmology.get_linP_Mpc_params(z, kp_Mpc)``) for one point.
    dkms_diMpc : array_like
        ``dkms/dMpc`` (km/s per Mpc), ``(n_z,)`` or ``(n_batch, n_z)``.
    model_igm : cup1d.models.igm.model_igm.IGM
        IGM histories (``F_model``, ``T_model``, ``P_model``; with
        ``arinyo_direct`` also ``A_model``, the Arinyo coefficients, which
        are then inputs too).
    like_params : mapping, optional
        IGM parameter values (physical, native names): scalars for one point
        or columns of shape ``(n_batch,)``; fiducial histories if omitted.

    Returns
    -------
    dict of str to ndarray
        Every input, ``(n_z,)`` for one point and ``(n_batch, n_z)`` for a
        batch; with ``mF`` also ``mF_fid``, the fiducial mean flux.

    Raises
    ------
    ValueError
        For an input without a model.
    """
    zs = np.atleast_1d(np.asarray(zs, dtype=float))
    columns, n_batch, scalar = as_columns(like_params)
    shape = (n_batch, len(zs))
    if not isinstance(linP_Mpc_params, Mapping):
        linP_Mpc_params = {
            name: np.asarray([params[name] for params in linP_Mpc_params], dtype=float)
            for name in linP_Mpc_params[0]
        }
    dkms_diMpc = np.broadcast_to(np.asarray(dkms_diMpc, dtype=float), shape)
    models = model_igm.models
    inputs = {}
    for key in emu_params:
        if key in LINEAR_POWER_INPUTS:
            inputs[key] = np.broadcast_to(np.asarray(linP_Mpc_params[key], dtype=float), shape)
        elif key == "mF":
            inputs[key] = models["F_model"].get_mean_flux(zs, like_params=columns)
            inputs["mF_fid"] = np.broadcast_to(models["F_model"].get_mean_flux(zs), shape)
        elif key == "gamma":
            inputs[key] = models["T_model"].get_gamma(zs, like_params=columns)
        elif key == "sigT_Mpc":
            inputs[key] = models["T_model"].get_sigT_kms(zs, like_params=columns) / dkms_diMpc
        elif key == "kF_Mpc":
            inputs[key] = models["P_model"].get_kF_kms(zs, like_params=columns) * dkms_diMpc
        elif key == "lambda_P":
            inputs[key] = 1000 / (models["P_model"].get_kF_kms(zs, like_params=columns) * dkms_diMpc)
        elif key in ARINYO_LABELS and "A_model" in models:
            # arinyo_direct: the fitted coefficient histories (cup1d.models.arinyo)
            inputs[key] = models["A_model"].get_arinyo(key, zs, like_params=columns)
        else:
            raise ValueError(f"no theory model for emulator input {key!r}")
    # (n_batch, n_z) arrays of their own (no broadcast views)
    inputs = {key: np.array(np.broadcast_to(value, shape), dtype=float) for key, value in inputs.items()}
    if scalar:
        return {key: value[0] for key, value in inputs.items()}
    return inputs


# emulator inputs that are positive by definition (amplitude of the linear
# power, slope of the temperature-density relation, thermal and pressure scales)
POSITIVE_INPUTS = ("Delta2_p", "gamma", "sigT_Mpc", "kF_Mpc", "lambda_P")


def admissible_inputs(emu_call, emu_params=None):
    """Whether emulator inputs are physical, for one point or a batch.

    The physical-input check of native cup1d
    (:meth:`cup1d.theory.theory.Theory.is_admissible`) and of the Cobaya theory
    of lya_interface, made before the training hull and the emulator: every
    input finite, ``0 < mF < 1``, and :data:`POSITIVE_INPUTS` positive, at
    every redshift.

    Parameters
    ----------
    emu_call : mapping
        Emulator inputs, ``(n_z,)`` for one point or ``(n_batch, n_z)``
        (:func:`emulator_inputs`).
    emu_params : sequence of str, optional
        Inputs to check (default: every key except ``mF_fid``).

    Returns
    -------
    bool or ndarray of bool
        One value for one point, ``(n_batch,)`` for a batch.
    """
    names = [name for name in (emu_params or emu_call) if name != "mF_fid"]
    ok = None
    for name in names:
        values = np.asarray(emu_call[name], dtype=float)
        good = np.isfinite(values)
        if name == "mF":
            good &= (values > 0) & (values < 1)
        elif name in POSITIVE_INPUTS:
            good &= values > 0
        ok = good if ok is None else ok & good
    if ok is None:
        return True
    ok = np.all(ok, axis=-1)
    return bool(ok) if np.ndim(ok) == 0 else ok
