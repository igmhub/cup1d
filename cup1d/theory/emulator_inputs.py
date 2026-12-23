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
#: filtering wavenumber of the gas (forest_mpg7), from the sigT history and the background
FILTERING_INPUT = "kF_filt_Mpc"
#: cumulative photoheating in eV per proton mass (forest_mpg7p_u0), a sampled history
HEATING_INPUT = "u0_eV_per_mp"


def filtering_factor(cosmology):
    """``C_S2 / (1.5 Omega_m H0^2)`` of a LaCE cosmology (rescaled cosmologies share the fiducial background).

    ``k_F,filt^-2 = factor * integral of sigT^2``, :mod:`forestflow.emulator.filtering`.
    """
    from forestflow.emulator import filtering

    bg = getattr(cosmology, "fid_cosmo", cosmology).get_background_params()
    return float(filtering.cosmology_factor(filtering.omega_m_cb(bg["ombh2"], bg["omch2"], bg["H0"]), bg["H0"]))


def filtering_input(zs, T_model, like_params, factor, n_nodes=None):
    """``kF_filt_Mpc`` ``(n_batch, n_z)`` from the sigT history (evaluated at the quadrature nodes, any redshift).

    ``like_params``: columns ``(n_batch,)`` or None; ``factor``: scalar or ``(n_batch,)``
    (:func:`filtering_factor`). Convention of :mod:`forestflow.emulator.filtering` (sigT held above z = 4.5,
    z_r = 15); 8 Gauss-Legendre nodes per redshift by default.
    """
    from forestflow.emulator import filtering

    q = filtering.filtering_quadrature(zs, filtering.N_NODES if n_nodes is None else n_nodes)
    z_all = np.r_[q.z_nodes.reshape(-1), q.z_hold]
    sig = np.atleast_2d(np.asarray(T_model.get_sigT_kms(z_all, like_params=like_params), dtype=float))
    s2 = sig**2
    nodes = s2[:, :-1].reshape(len(s2), *q.z_nodes.shape)
    factor = np.broadcast_to(np.asarray(factor, dtype=float), (len(s2),))
    return filtering.filtering_wavenumber(nodes, s2[:, -1], q, factor)


def emulator_inputs(emu_params, zs, linP_Mpc_params, dkms_diMpc, model_igm, like_params=None,
                    filtering_factor=None):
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
    filtering_factor : float or array_like, optional
        Background factor of the filtering scale (:func:`filtering_factor`),
        scalar or ``(n_batch,)``; required for ``kF_filt_Mpc``.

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
        elif key == FILTERING_INPUT and "kF_filt_kms" in models["P_model"].list_coeffs:
            # forest_mpg7a: the filtering scale is a sampled history (km/s, like kF)
            inputs[key] = models["P_model"].get_kF_kms(zs, like_params=columns, name_par="kF_filt_kms") * dkms_diMpc
        elif key == FILTERING_INPUT:
            if filtering_factor is None:
                raise ValueError("kF_filt_Mpc needs filtering_factor (the background of each point)")
            inputs[key] = filtering_input(zs, models["T_model"], columns, filtering_factor)
        elif key == HEATING_INPUT and HEATING_INPUT in models["P_model"].list_coeffs:
            inputs[key] = models["P_model"].get_u0(zs, like_params=columns)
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
POSITIVE_INPUTS = ("Delta2_p", "gamma", "sigT_Mpc", "kF_Mpc", "lambda_P", FILTERING_INPUT, HEATING_INPUT)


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
