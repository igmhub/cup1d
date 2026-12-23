"""Prepared IGM histories and observation model (NumPy or JAX).

Setup reads the existing cup1d model objects once (fiducial histories,
redshift nodes, stored coefficients, line constants) and freezes them as
arrays on fixed redshift and wavenumber grids. Evaluation is a pure function
of the ordered free-parameter array ``theta`` (shape ``(n_batch, n_free)``)
using the same formulas as the classes (:func:`si_mult_row`,
:func:`si_add_row`, :func:`hcd_rogers_row`, :func:`resolution_correction`).

Supported (the DR1+hires baseline): ``pivot`` and ``interp_lin`` histories
with ``exp``, ``const`` or ``square`` output types; the McDonald metal model
(``SiMult`` + ``SiAdd``), the ``new_rogers`` HCD model, the exponential or
linear resolution correction and no IC correction. Anything else is rejected
at setup.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cup1d.models.contaminants.HCD.hcd_model_rogers_class import HCD_Model_Rogers, hcd_rogers_row
from cup1d.models.contaminants.metals.si_add import SiAdd, si_add_row
from cup1d.models.contaminants.metals.si_mult import SiMult, si_mult_row
from cup1d.models.contaminants.resolution import resolution_correction

from cup1d.utils.otypes import soft_floor

from .backend import Backend

OTYPES = ("const", "exp", "square", "exp_soft")
IGM_FAMILIES = (("F_model", "tau_eff"), ("T_model", "sigT_kms"),
                ("T_model", "gamma"), ("P_model", "kF_kms"))


def igm_families(theory):
    """IGM_FAMILIES plus the sampled filtering scale (forest_mpg7a) or heating (forest_mpg7p_u0) when the pressure model has it."""
    sampled = theory.model_igm.models["P_model"].list_coeffs
    return IGM_FAMILIES + tuple(("P_model", name) for name in ("kF_filt_kms", "u0_eV_per_mp") if name in sampled)


def _frozen(values, backend):
    if backend.name == "jax":
        return backend.xp.asarray(values)
    array = np.array(values, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PreparedHistory:
    """One coefficient family on a fixed redshift grid.

    ``kind`` is ``pivot`` (Horner polynomial in ``xz``), ``interp_lin``
    (``np.interp`` with prepared segments ``lo``/``hi``, offsets ``dx`` and
    widths ``h``) or ``constant`` (one stored coefficient). ``free`` pairs
    ``(theta index, coefficient position)`` replace stored coefficients.
    ``fiducial`` multiplies the transformed history (IGM families) or is None.
    """

    name: str
    kind: str
    otype: str
    stored: tuple[float, ...]
    free: tuple[tuple[int, int], ...]
    xz: object = None
    lo: tuple[int, ...] = ()
    hi: tuple[int, ...] = ()
    dx: object = None
    h: object = None
    fiducial: object = None
    soft_floor: float = 0.0  # A0 of exp_soft families


def prepare_history(model, name, z, free_names, backend: Backend, fiducial=None):
    """Freeze one family of a :class:`CoefficientHistories` model at ``z``."""
    z = np.atleast_1d(np.asarray(z, dtype=float))
    ztype = model.prop_coeffs[name + "_ztype"]
    otype = model.prop_coeffs[name + "_otype"]
    if otype not in OTYPES:
        raise ValueError(f"{name}: unsupported otype {otype!r}")
    stored = tuple(float(value) for value in np.asarray(model.coeffs[name], dtype=float))
    pivot = ztype == "pivot"
    free = []
    for index in range(model.n_pars[name]):
        parameter = f"{name}_{index}"
        if parameter not in free_names:
            raise ValueError(f"{parameter} is a model coefficient but not a free parameter")
        free.append((free_names.index(parameter), len(stored) - 1 - index if pivot else index))
    fid = None if fiducial is None else _frozen(fiducial, backend)
    floor = soft_floor(model.prop_coeffs, name) if otype == "exp_soft" else 0.0
    if pivot:
        xz = np.log((1 + z) / (1 + model.z_0))
        return PreparedHistory(name, "pivot", otype, stored, tuple(free), xz=_frozen(xz, backend), fiducial=fid, soft_floor=floor)
    if not ztype.startswith("interp"):
        raise ValueError(f"{name}: unsupported ztype {ztype!r}")
    if len(stored) == 1:
        return PreparedHistory(name, "constant", otype, stored, tuple(free), fiducial=fid, soft_floor=floor)
    if ztype != "interp_lin":
        raise ValueError(f"{name}: only interp_lin interpolation is supported, got {ztype!r}")
    nodes = np.asarray(model.prop_coeffs[name + "_znodes"], dtype=float)
    if len(nodes) != len(stored) or np.any(np.diff(nodes) <= 0):
        raise ValueError(f"{name}: nodes must be increasing, one per coefficient")
    # np.interp: clamp outside, exact node values, slope*(x - x_j) + f_j inside
    lo, hi, dx, h = [], [], [], []
    for value in z:
        if value <= nodes[0]:
            lo.append(0); hi.append(0); dx.append(0.0); h.append(1.0)
        elif value >= nodes[-1]:
            lo.append(len(nodes) - 1); hi.append(len(nodes) - 1); dx.append(0.0); h.append(1.0)
        else:
            j = int(np.searchsorted(nodes, value, side="right") - 1)
            lo.append(j); hi.append(j + 1)
            dx.append(value - nodes[j]); h.append(nodes[j + 1] - nodes[j])
    return PreparedHistory(name, "interp_lin", otype, stored, tuple(free),
                           lo=tuple(lo), hi=tuple(hi), dx=_frozen(dx, backend),
                           h=_frozen(h, backend), fiducial=fid, soft_floor=floor)


def evaluate_history(history: PreparedHistory, theta, xp):
    """History after the output transform, ``(n_batch, n_z)``.

    ``theta`` is ``(n_batch, n_free)``. Mirrors
    :meth:`cup1d.models.history.CoefficientHistories.get_value_batch`.
    """
    n_batch = theta.shape[0]
    columns = [xp.full((n_batch,), value) for value in history.stored]
    for index, position in history.free:
        columns[position] = theta[:, index]
    if history.kind == "pivot":
        ln_out = xp.zeros((n_batch, history.xz.shape[0]))
        for column in columns:  # Horner, as numpy.polyval
            ln_out = ln_out * history.xz[None, :] + column[:, None]
    elif history.kind == "constant":
        ln_out = columns[0][:, None]  # broadcast to n_z by the caller
    else:
        coeff = xp.stack(columns, axis=1)
        f_lo = coeff[:, list(history.lo)]
        f_hi = coeff[:, list(history.hi)]
        ln_out = (f_hi - f_lo) / history.h[None, :] * history.dx[None, :] + f_lo
    if history.otype == "exp":
        out = xp.exp(ln_out)
    elif history.otype == "square":
        out = ln_out**2
    elif history.otype == "exp_soft":
        out = xp.exp(ln_out) - history.soft_floor
    else:
        out = ln_out
    if history.fiducial is not None:
        out = out * history.fiducial[None, :]
    return out


def _constant_width(history, n_z, xp, values):
    """Broadcast a z-independent history to ``(n_batch, n_z)``."""
    if history.kind == "constant" and values.shape[1] != n_z:
        return values * xp.ones((1, n_z))
    return values


@dataclass(frozen=True)
class PreparedObservation:
    """Fixed IGM histories, contaminants and DESI-only resolution.

    ``igm`` histories are evaluated at ``z_union`` (emulator inputs);
    ``metal``/``hcd``/``resolution`` histories at ``z_fine`` (the group
    redshifts of the shared fine grid, ``k_fine`` rows in s/km).
    ``resolution_keys`` are the data sets that receive the resolution
    correction; ``data_keys`` keep the data order of the likelihood.
    """

    z_union: object
    igm: dict
    z_fine: tuple[float, ...]
    k_fine: tuple[object, ...]
    fine_to_union: tuple[int, ...]
    metal: dict
    hcd: dict
    resolution: object
    resolution_form: str
    data_keys: tuple[str, ...]
    resolution_keys: tuple[str, ...]
    si_mult_constants: tuple
    si_add_constants: tuple
    hcd_constants: tuple
    ic_correction: tuple | None = None  # Nyx IC factor per fine redshift (fixed: k, z only)
    # analytic marginalization of R_coeff (YAML analytic_marg, R_form: linear): the resolution history of the
    # marginalized coefficients at z_fine, (n_marg, n_fine), so R(z_i) = sum_j a_j marg_weights[j, i]; None otherwise
    marg_weights: object = None
    si2_si2_multiplicative: bool = False


def prepare_observation(like, backend: Backend):
    """Freeze the baseline IGM and observation model of a ``Likelihood``.

    Parameters
    ----------
    like : cup1d.likelihood.likelihood.Likelihood
        A built likelihood. Its theory models are read here only.
    backend : Backend

    Returns
    -------
    PreparedObservation
    """
    theory = like.theory
    free_names = list(like.free_params)
    cont = theory.model_cont
    if set(cont.metal_models) != {"Si_mult", "Si_add"} or not isinstance(cont.metal_models["Si_mult"], SiMult) \
            or not isinstance(cont.metal_models["Si_add"], SiAdd):
        raise ValueError("only the McDonald metal model (SiMult + SiAdd) is supported")
    if not isinstance(cont.hcd_model, HCD_Model_Rogers):
        raise ValueError("only the new_rogers HCD model is supported")
    if getattr(theory, "resolution_correction", None):
        raise ValueError("emulator resolution correction is not supported")
    groups = like.Rebin_data.groups
    if len(groups) != 1:
        raise ValueError("the prepared observation model expects one group sharing a fine grid")
    keys = tuple(groups[0])
    lead = keys[0]
    z_fine = np.atleast_1d(np.asarray(like.Rebin_data.zs[lead], dtype=float))
    k_fine = tuple(np.asarray(row, dtype=float) for row in like.Rebin_data.k_ikms[lead])
    for key in keys[1:]:
        if not np.array_equal(np.atleast_1d(like.Rebin_data.zs[key]), z_fine):
            raise ValueError("data sets of a group must share redshifts")
    z_union = np.unique(np.concatenate([np.atleast_1d(zs) for zs in like.Rebin_data.zs.values()]))
    fine_to_union = tuple(int(i) for i in np.searchsorted(z_union, z_fine))

    igm = {}
    for model_key, name in igm_families(theory):
        model = theory.model_igm.models[model_key]
        fiducial = np.asarray(model.fid_interp[name](z_union), dtype=float)
        igm[name] = prepare_history(model, name, z_union, free_names, backend, fiducial=fiducial)

    metal = {}
    for label in ("Si_mult", "Si_add"):
        model = cont.metal_models[label]
        for name in model.list_coeffs:
            metal[name] = prepare_history(model, name, z_fine, free_names, backend)
    hcd = {name: prepare_history(cont.hcd_model, name, z_fine, free_names, backend)
           for name in cont.hcd_model.list_coeffs}
    resolution_model = theory.model_syst.resolution_model
    marg_names = list(getattr(like, "marg_names", None) or [])
    marg_weights = None
    if marg_names:
        # only R_coeff can be marginalized here: linear in its coefficients with R_form linear (P = b + T a)
        if any(not name.startswith("R_coeff_") for name in marg_names):
            raise ValueError("the prepared likelihood marginalizes R_coeff only (analytic_marg: {R_coeff: sigma})")
        if resolution_model.form != "linear":
            raise ValueError("analytic marginalization of R_coeff needs fid_syst.R_form: linear")
        if any(name.startswith("R_coeff") for name in free_names):
            raise ValueError("R_coeff coefficients both sampled and marginalized")
        augmented = free_names + marg_names
        history = prepare_history(resolution_model, "R_coeff", z_fine, augmented, Backend("numpy", np))
        if history.otype != "const":
            raise ValueError("analytic marginalization of R_coeff needs R_coeff_otype: const")
        unit = np.zeros((len(marg_names), len(augmented)))
        unit[:, len(free_names):] = np.eye(len(marg_names))
        weights = _constant_width(history, len(z_fine), np, evaluate_history(history, unit, np))
        marg_weights = _frozen(weights, backend)
        resolution = None
    else:
        resolution = prepare_history(resolution_model, "R_coeff", z_fine, free_names, backend)
    syst_labels = getattr(like.args, "syst_data_labels", None)
    has_r = bool(marg_names) or any(name.startswith("R_coeff") for name in free_names)
    from cup1d.models.observation import applies_resolution

    synth_cov = getattr(like.args, "synth_cov_label", None)
    resolution_keys = tuple(key for key in keys
                            if has_r and applies_resolution(key, syst_labels, synth_cov))

    si_mult = cont.metal_models["Si_mult"]
    si_add = cont.metal_models["Si_add"]
    rogers = cont.hcd_model
    return PreparedObservation(
        _frozen(z_union, backend), igm, tuple(float(z) for z in z_fine),
        tuple(_frozen(row, backend) for row in k_fine), fine_to_union,
        metal, hcd, resolution, resolution_model.form, keys, resolution_keys,
        (si_mult.switches(), dict(si_mult.rat), dict(si_mult.dv)),
        (si_add.switches(), dict(si_add.rat), dict(si_add.dv)),
        (tuple(rogers.a_0), tuple(rogers.a_1), tuple(rogers.b_0), tuple(rogers.b_1), float(rogers.z_0)),
        _ic_correction(cont, z_fine, k_fine, backend), marg_weights,
        cont.si2_si2_multiplicative,
    )


def _ic_correction(cont, z_fine, k_fine, backend):
    """The Nyx single-fluid IC factor of the theory (``args.ic_correction``), or None."""
    if not cont.ic_correction:
        return None
    from cup1d.models.contaminants.model_contaminants import ref_nyx_ic_correction

    return tuple(_frozen(np.asarray(row, dtype=float)[None, :], backend)
                 for row in ref_nyx_ic_correction(list(k_fine), z_fine))


def _histories(prepared_histories, theta, n_z, xp):
    return {name: _constant_width(history, n_z, xp, evaluate_history(history, theta, xp))
            for name, history in prepared_histories.items()}


def build_observation_evaluator(prepared: PreparedObservation, backend: Backend):
    """Bind pure IGM-history and observation-model functions.

    Returns
    -------
    igm_histories : callable
        ``theta -> {tau_eff, mF, sigT_kms, gamma, kF_kms}``, each
        ``(n_batch, n_z_union)``.
    contaminants : callable
        ``(theta, mF_union) -> {cont_mul_metals, cont_add_metals, cont_HCD}``,
        one ``(n_batch, n_k)`` array per fine redshift.
    observe : callable
        ``(theta, P1D_kms_fine, mF_union) -> {data key: [rows]}``: the
        contaminated fine P1D of the group, then each data set's own
        resolution correction (DESI only in the baseline). With R_coeff
        marginalized (``prepared.marg_weights``) the rows are at R = 0 and the
        mapping also has ``"_resolution_templates"``: ``{key: [rows]}`` of
        ``dP/dR(z)`` (the group P1D times ``2 R_DESI(z)^2 k^2``) for the data
        sets that take the resolution correction.
    """
    xp = backend.xp
    n_union = len(prepared.z_union)
    n_fine = len(prepared.z_fine)

    def igm_histories(theta):
        theta = xp.atleast_2d(xp.asarray(theta))
        values = _histories(prepared.igm, theta, n_union, xp)
        values["mF"] = xp.exp(-values["tau_eff"])
        return values

    def contaminants(theta, mF_union):
        theta = xp.atleast_2d(xp.asarray(theta))
        mF = mF_union[:, list(prepared.fine_to_union)]
        metal = _histories(prepared.metal, theta, n_fine, xp)
        hcd = _histories(prepared.hcd, theta, n_fine, xp)
        mult_off, mult_rat, mult_dv = prepared.si_mult_constants
        add_off, add_rat, add_dv = prepared.si_add_constants
        a_0, a_1, b_0, b_1, z_0 = prepared.hcd_constants
        mult, add, hcd_rows = [], [], []
        for iz, z in enumerate(prepared.z_fine):
            k = prepared.k_fine[iz][None, :]
            mult.append(si_mult_row(metal, iz, mF, k, mult_off, mult_rat, mult_dv, xp=xp))
            pair = si_add_row(metal, iz, k, add_off, add_rat, add_dv, xp=xp)
            if prepared.si2_si2_multiplicative:
                mult[-1] = mult[-1] * (1 + pair)
                pair = xp.zeros_like(pair)
            add.append(pair)
            hcd_rows.append(hcd_rogers_row(hcd, iz, z, k, a_0, a_1, b_0, b_1, z_0, xp=xp))
        return {"cont_mul_metals": mult, "cont_add_metals": add, "cont_HCD": hcd_rows}

    def resolution(theta):
        theta = xp.atleast_2d(xp.asarray(theta))
        values = _constant_width(prepared.resolution, n_fine, xp,
                                 evaluate_history(prepared.resolution, theta, xp))
        return [resolution_correction(values[:, iz, None], z, prepared.k_fine[iz][None, :],
                                      prepared.resolution_form, xp=xp)
                for iz, z in enumerate(prepared.z_fine)]

    def observe(theta, P1D_kms_fine, mF_union):
        theta = xp.atleast_2d(xp.asarray(theta))
        cont = contaminants(theta, mF_union)
        # P_obs = (C_HCD C_mul IC P + C_add) C_res (IC = 1 without the Nyx IC
        # correction); the group is contaminated once, each data set then
        # applies its own resolution
        ic = prepared.ic_correction
        group = [(cont["cont_HCD"][iz] * cont["cont_mul_metals"][iz]
                  * (P1D_kms_fine[iz] if ic is None else ic[iz] * P1D_kms_fine[iz])
                  + cont["cont_add_metals"][iz]) for iz in range(n_fine)]
        out = {}
        if prepared.marg_weights is not None:
            # linear form: P = group (1 + R(z) x(z, k)), x = 2 R_DESI^2 k^2; base at R = 0 and the template
            # group x for R(z) = 1 (mixed into the coefficients with marg_weights after rebinning)
            unit = [resolution_correction(1.0, z, prepared.k_fine[iz][None, :], "linear", xp=xp) - 1.0
                    for iz, z in enumerate(prepared.z_fine)]
            templates = {}
            for key in prepared.data_keys:
                out[key] = list(group)
                if key in prepared.resolution_keys:
                    templates[key] = [power * x for power, x in zip(group, unit)]
            out["_resolution_templates"] = templates
            return out
        correction = resolution(theta) if prepared.resolution_keys else None
        for key in prepared.data_keys:
            if key in prepared.resolution_keys:
                out[key] = [power * factor for power, factor in zip(group, correction)]
            else:
                out[key] = list(group)
        return out

    return igm_histories, contaminants, observe, resolution
