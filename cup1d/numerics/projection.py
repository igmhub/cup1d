"""Prepared emulator P1D (ForestFlow projection or LaCE GP), interpolation and rebinning (NumPy or JAX).

The fixed-background DR1+hires forward model as a pure function of the
ordered free-parameter array:

1. emulator inputs: ``Delta2_p``/``n_p`` from the prepared primordial
   rescaling (T2), IGM histories (T4), ``sigT_Mpc = sigT_kms / M`` and
   ``kF_Mpc = kF_kms * M`` with the fixed ``M(z)``;
2. Arinyo coefficients from ForestFlow's frozen GP mean (T3);
3. Arinyo P3D on the fixed ``k``-``mu`` quadrature nodes of the union
   emulator grid, with ForestFlow's cached fiducial linear power times the
   analytic primordial ratio, projected with fixed Gauss--Legendre weights;
4. ``P1D_kms = M * P1D_Mpc``, then the cubic spline in ``(ln k, ln P)`` to the
   fine grid as one precomputed linear operator per redshift (SciPy
   ``CubicSpline`` with its default not-a-knot ends, the operator of
   :func:`cup1d.theory.projection.interpolate_p1d`);
5. the observation model (T4) and the fixed bin-averaging matrices of
   :class:`cup1d.utils.rebinning.Rebinning`.

All geometry, CAMB/LaCE linear power, spline and rebinning matrices are
computed at setup; the evaluation contains no cosmology object, cache or
SciPy call. A non-finite or non-positive projected P1D row is reported in
``p1d_valid`` (the NumPy route turns it into NaN and rejects the point);
logarithms use safe arguments so invalid rows cannot produce NaN gradients
in valid ones.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from forestflow.emulator.arinyo_gp_numerics import evaluate_numerical
from forestflow.model.arinyo import arinyo_nonlinear_correction, arinyo_p3d_terms
from forestflow.statistics.p1d import P1DIntegratorKMu
from lace.cosmo.rescale_cosmology import primordial_power_scaling

from .backend import Backend
from .cosmology import build_primordial_evaluator, prepare_primordial
from .observation import build_observation_evaluator, prepare_observation

GP_INPUTS = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
# reference redshift of the derived quantities beside the data redshifts
# (effective redshift of the DESI Lya BAO measurements)
Z_REF = (2.33,)
# emulator inputs of arinyo_direct kept as derived quantities
DIRECT_STORED = ("Delta2_p", "n_p", "mF")


def _frozen(values, backend):
    if backend.name == "jax":
        return backend.xp.asarray(values)
    array = np.array(values, dtype=np.float64, copy=True)
    array.setflags(write=False)
    return array


def spline_operator(x_in, x_out):
    """Matrix ``B`` with ``CubicSpline(x_in, y)(x_out) == B @ y`` (not-a-knot)."""
    x_in = np.asarray(x_in, dtype=float)
    return np.asarray(CubicSpline(x_in, np.eye(len(x_in)), axis=0)(np.asarray(x_out, dtype=float)))


@dataclass(frozen=True)
class PreparedProjection:
    """Fixed arrays of the ForestFlow projection for the union emulator grid."""

    z_union: object
    M: object
    k_emu_kms: object
    k3d: object
    mu: object
    weights: object
    fid_linP: object
    growth_rate: object
    fid_As: float
    fid_ns: float
    pivot_scalar: float
    gp_state: object
    interpolation: tuple
    group_slices: dict
    rebin: dict
    data_keys: tuple
    index_As: int
    index_ns: int
    # LaCE GP emulator (lace_mpg) instead of the ForestFlow projection: the
    # coefficients of its P1D basis (cup1d.numerics.lace_gp); None for ForestFlow
    lace_state: object = None
    lace_basis: object = None
    lace_mF_grid: object = None
    lace_norm: object = None
    # arinyo_direct: the coefficient histories at z_union, ((label, history, sign), ...)
    # in ARINYO_LABELS order, instead of the GP (gp_state None)
    arinyo_histories: tuple = None


def prepare_projection(like, backend: Backend):
    """Freeze the emulator P1D (ForestFlow projection or LaCE GP) of a built baseline likelihood."""
    theory, emulator = like.theory, like.theory.emulator
    lace = not getattr(emulator, "forestflow", False) and emulator.label == "lace_mpg"
    direct = getattr(emulator, "forestflow", False) and emulator.label == "arinyo_direct"
    if not lace and (not getattr(emulator, "forestflow", False)
                     or emulator.label not in ("forest_mpg_gp", "arinyo_direct")):
        raise ValueError("the prepared projection supports forest_mpg_gp, arinyo_direct and lace_mpg only")
    if "Si_kaiser" in getattr(theory.model_cont, "metal_models", {}):
        raise ValueError("Kaiser metal moments are not supported")
    names = list(like.free_params)
    z_union, k_union, slices = like._union_emulator_grid()
    lengths = {len(row) for row in k_union}
    if len(lengths) != 1:
        raise ValueError("the prepared projection expects equal-length emulator rows")
    fid = theory.fid_cosmo["cosmo"]
    M = np.asarray(fid.get_dkms_dMpc(z_union), dtype=float)
    k_emu_kms = np.asarray(k_union, dtype=float)
    k_emu_iMpc = k_emu_kms * M[:, None]
    fid_primordial = fid.get_primordial_params()
    if lace:
        from .lace_gp import basis_matrix, lace_gp_state, normalization_tables

        if tuple(emulator.emu_params) != GP_INPUTS:
            raise ValueError(f"unexpected LaCE emulator inputs {emulator.emu_params}")
        state = lace_gp_state(emulator.model, xp=backend.xp)
        grid, tables = normalization_tables(emulator.model, k_emu_iMpc)
        lace_arrays = (state, _frozen(basis_matrix(k_emu_iMpc, state.kmax_Mpc), backend),
                       _frozen(grid, backend), _frozen(tables, backend))
        k3d = mu = weights = fid_linP = None
    else:
        integrator = emulator.integrator
        if not isinstance(integrator, P1DIntegratorKMu):
            raise ValueError("the prepared projection supports the k_mu quadrature only")
        k3d, mu, weights = integrator.geometry(k_emu_iMpc)
        model = emulator.model.model_Arinyo
        if model.linear.fiducial_cosmology is not fid or not model.linear.cache_fiducial_linP:
            raise ValueError("ForestFlow must rescale cup1d's fiducial cosmology with its fiducial cache")
        fid_linP = np.asarray(model.linear._fiducial_linP_Mpc_cached(z_union, k3d), dtype=float)
        lace_arrays = (None, None, None, None)
    growth = np.asarray(fid.get_growth_rate(z_union), dtype=float)

    # one group sharing the fine grid; its emulator rows in union order
    group = tuple(like.Rebin_data.groups[0])
    lead = group[0]
    fine = [np.asarray(row, dtype=float) for row in like.Rebin_data.k_ikms[lead]]
    interpolation = []
    for iz, (iu, a, b) in enumerate(slices[lead]):
        if (a, b) != (0, k_emu_kms.shape[1]):
            raise ValueError("each data redshift must use its union emulator row")
        interpolation.append(_frozen(spline_operator(np.log(k_emu_kms[iu]), np.log(fine[iz])), backend))
    for key in group[1:]:
        if slices[key] != slices[lead]:
            raise ValueError("data sets of a group must share their emulator rows")
    rebin = {key: tuple(_frozen(w, backend) for w in like.Rebin_data._weights(key)) for key in group}
    state = None
    arinyo_histories = None
    if direct:
        arinyo_histories = prepare_arinyo_histories(like, z_union, backend)
    elif not lace:
        state = emulator.model.emulator.numerical_state(xp=backend.xp)
        if tuple(state.input_labels) != GP_INPUTS:
            raise ValueError(f"unexpected GP input order {state.input_labels}")
    frozen = lambda values: None if values is None else _frozen(values, backend)
    return PreparedProjection(
        _frozen(z_union, backend), _frozen(M, backend), _frozen(k_emu_kms, backend),
        frozen(k3d), frozen(mu), frozen(weights),
        frozen(fid_linP), _frozen(growth, backend),
        float(fid_primordial["As"]), float(fid_primordial["ns"]),
        float(fid.CAMBparams.InitPower.pivot_scalar), state, tuple(interpolation),
        {key: tuple(item[0] for item in slices[key]) for key in group}, rebin, group,
        names.index("As"), names.index("ns"), *lace_arrays, arinyo_histories,
    )


def prepare_arinyo_histories(like, z, backend: Backend):
    """Freeze the ``arinyo_direct`` coefficient histories (``theory.model_igm.models["A_model"]``) at ``z``."""
    from cup1d.emulator.arinyo_direct import ARINYO_LABELS

    from .observation import prepare_history

    model = like.theory.model_igm.models["A_model"]
    free = list(like.free_params)
    return tuple((name, prepare_history(model, name, np.asarray(z, dtype=float), free, backend),
                  float(model.sign(name))) for name in ARINYO_LABELS)


def evaluate_arinyo_histories(histories, theta, n_z, xp):
    """``(n_batch, n_z, 8)`` Arinyo coefficients of the prepared ``arinyo_direct`` histories."""
    from .observation import _constant_width, evaluate_history

    return xp.stack([sign * _constant_width(history, n_z, xp, evaluate_history(history, theta, xp))
                     for _, history, sign in histories], axis=-1)


@dataclass(frozen=True)
class PreparedReference:
    """Emulator inputs at reference redshifts (``Z_REF``) for the derived quantities only.

    ``primordial`` gives ``Delta2_p``, ``n_p`` there, ``igm`` the IGM
    histories (:data:`cup1d.numerics.observation.IGM_FAMILIES`, with their
    fiducial at ``z``), ``M`` and ``growth_rate`` the fixed background.
    """

    z: object
    primordial: object
    igm: dict
    M: object
    growth_rate: object
    arinyo_histories: tuple = None  # arinyo_direct: the coefficient histories at z


def prepare_reference(like, backend: Backend, z_ref=Z_REF):
    """Freeze the histories and linear power at the reference redshifts ``z_ref``."""
    from .observation import IGM_FAMILIES, prepare_history

    theory = like.theory
    z = np.atleast_1d(np.asarray(z_ref, dtype=float))
    fid = theory.fid_cosmo["cosmo"]
    free = list(like.free_params)
    primordial = prepare_primordial(theory, z, tuple(np.ones(1) for _ in z), backend)
    igm = {}
    for model_key, name in IGM_FAMILIES:
        model = theory.model_igm.models[model_key]
        fiducial = np.asarray(model.fid_interp[name](z), dtype=float)
        igm[name] = prepare_history(model, name, z, free, backend, fiducial=fiducial)
    arinyo = None
    if getattr(theory.emulator, "label", None) == "arinyo_direct":
        arinyo = prepare_arinyo_histories(like, z, backend)
    return PreparedReference(_frozen(z, backend), primordial, igm,
                             _frozen(np.asarray(fid.get_dkms_dMpc(z), dtype=float), backend),
                             _frozen(np.asarray(fid.get_growth_rate(z), dtype=float), backend), arinyo)


@dataclass(frozen=True)
class PreparedForwardModel:
    """Every prepared part of the baseline forward model."""

    names: tuple[str, ...]
    primordial: object
    observation: object
    projection: PreparedProjection
    reference: object = None  # PreparedReference: derived quantities at Z_REF


def prepare_forward_model(like, backend: Backend, reference=True):
    """Prepare cosmology (T2), observation (T4) and projection (T5) arrays.

    ``reference``: also the inputs at :data:`Z_REF` (derived quantities only).
    """
    projection = prepare_projection(like, backend)
    k_rows = tuple(np.asarray(projection.k_emu_kms[iz]) * float(projection.M[iz])
                   for iz in range(len(projection.z_union)))
    primordial = prepare_primordial(like.theory, np.asarray(projection.z_union), k_rows, backend,
                                    free_parameter_names=tuple(like.free_params))
    observation = prepare_observation(like, backend)
    if not np.array_equal(np.asarray(observation.z_union), np.asarray(projection.z_union)):
        raise ValueError("observation and projection redshift grids differ")
    ref = prepare_reference(like, backend) if reference else None
    return PreparedForwardModel(tuple(like.free_params), primordial, observation, projection, ref)


def _gp_inputs(linear, igm, M):
    """GP inputs (comoving units) from the linear power and the IGM histories at fixed ``M(z)``."""
    return {
        "Delta2_p": linear["Delta2_p"], "n_p": linear["n_p"], "mF": igm["mF"],
        "sigT_Mpc": igm["sigT_kms"] / M[None, :], "gamma": igm["gamma"],
        "kF_Mpc": igm["kF_kms"] * M[None, :],
    }


def build_derived_model(prepared: PreparedForwardModel, backend: Backend):
    """Bind ``theta -> derived quantities`` of a batch (no P1D projection).

    Returns ``z`` (the emulator redshifts), and for ``theta`` ``(n_batch,
    n_free)``: ``emulator_inputs`` (``Delta2_p``, ``n_p``, ``mF``,
    ``sigT_Mpc``, ``gamma``, ``kF_Mpc``, comoving units, ``(n_batch, n_z)``
    each), ``star`` (``Delta2_star``, ``n_star``, ``(n_batch,)``),
    ``arinyo`` (ForestFlow's GP mean of the Arinyo coefficients,
    ``(n_batch, n_z, n_arinyo)``, names in ``labels``) and ``growth_rate``
    (``(n_z,)``, fixed background). With ``prepared.reference``, also
    ``reference``: ``z``, ``emulator_inputs``, ``arinyo`` and
    ``growth_rate`` at :data:`Z_REF` (same layout, ``n_ref`` redshifts).
    """
    xp = backend.xp
    proj = prepared.projection
    primordial = build_primordial_evaluator(prepared.primordial, backend)
    igm_histories, _, _, _ = build_observation_evaluator(prepared.observation, backend)
    ref = prepared.reference
    ref_primordial = None if ref is None else build_primordial_evaluator(ref.primordial, backend)

    direct = proj.arinyo_histories is not None

    def arinyo_of(inputs, theta, histories):
        if direct:
            return evaluate_arinyo_histories(histories, theta, inputs["mF"].shape[1], xp)
        physical = xp.stack([inputs[name] for name in GP_INPUTS], axis=-1)
        if proj.lace_state is None:
            return evaluate_numerical(physical, proj.gp_state, xp=xp)
        return xp.zeros(physical.shape[:-1] + (0,))  # LaCE: no Arinyo coefficients

    def stored(inputs):
        # arinyo_direct: only the inputs it uses (the other IGM histories are fixed)
        return {name: inputs[name] for name in DIRECT_STORED} if direct else inputs

    def derived(theta):
        theta = xp.atleast_2d(xp.asarray(theta))
        As, ns = theta[:, proj.index_As], theta[:, proj.index_ns]
        _, linear, star = primordial(As, ns)
        inputs = _gp_inputs(linear, igm_histories(theta), proj.M)
        out = {"emulator_inputs": stored(inputs), "star": {"Delta2_star": star["Delta2_star"],
                                                           "n_star": star["n_star"]},
               "arinyo": arinyo_of(inputs, theta, proj.arinyo_histories), "growth_rate": proj.growth_rate}
        if ref is not None:
            from .observation import evaluate_history

            igm = {name: evaluate_history(history, theta, xp) for name, history in ref.igm.items()}
            n_ref = ref.z.shape[0]
            igm = {name: value * xp.ones((1, n_ref)) for name, value in igm.items()}
            igm["mF"] = xp.exp(-igm["tau_eff"])
            _, ref_linear, _ = ref_primordial(As, ns)
            ref_inputs = _gp_inputs(ref_linear, igm, ref.M)
            out["reference"] = {"z": ref.z, "emulator_inputs": stored(ref_inputs),
                                "arinyo": arinyo_of(ref_inputs, theta, ref.arinyo_histories),
                                "growth_rate": ref.growth_rate}
        return out

    if direct:
        labels = tuple(name for name, _, _ in proj.arinyo_histories)
    else:
        labels = () if proj.lace_state is not None else tuple(proj.gp_state.output_labels)
    return derived, np.asarray(proj.z_union, dtype=float), labels


def build_forward_model(prepared: PreparedForwardModel, backend: Backend, safe_inputs=None):
    """Bind the pure forward model ``theta -> stages``.

    ``theta`` is ``(n_batch, n_free)`` (or one point, ``(n_free,)``, treated
    as a batch of one) in ``prepared.names`` order. The returned mapping has
    ``emulator_inputs`` (``(n_batch, n_z)`` each), ``arinyo``
    (``(n_batch, n_z, 8)``), ``P1D_Mpc`` on the emulator grid, ``p1d_valid``
    (``(n_batch,)``: every projected row finite and positive), ``fine``
    (per data set, one ``(n_batch, n_k_fine)`` row per redshift after the
    observation model), ``binned`` (per data set, rows on the data bins) and
    ``blob`` (``Delta2_star``, ``n_star``) and ``inputs_admissible``
    (``(n_batch,)``: every input finite, ``0 < mF < 1`` and ``Delta2_p``,
    ``gamma``, ``sigT_Mpc``, ``kF_Mpc`` positive, as
    :func:`cup1d.theory.emulator_inputs.admissible_inputs`).

    ``safe_inputs`` (one ``(n_z,)`` array per GP input) replaces the inputs
    of inadmissible rows before the GP and the projection, so such rows
    stay finite and cannot inject NaN into derivatives of other rows; their
    outputs are meaningless and must be masked by the caller.
    """
    xp = backend.xp
    proj = prepared.projection
    primordial = build_primordial_evaluator(prepared.primordial, backend)
    igm_histories, _, observe, _ = build_observation_evaluator(prepared.observation, backend)

    def emulator_inputs(theta):
        theta = xp.atleast_2d(xp.asarray(theta))
        As, ns = theta[:, proj.index_As], theta[:, proj.index_ns]
        _, linear, star = primordial(As, ns)
        igm = igm_histories(theta)
        inputs = {
            "Delta2_p": linear["Delta2_p"], "n_p": linear["n_p"], "mF": igm["mF"],
            "sigT_Mpc": igm["sigT_kms"] / proj.M[None, :], "gamma": igm["gamma"],
            "kF_Mpc": igm["kF_kms"] * proj.M[None, :],
        }
        return inputs, star

    def projected(theta, inputs):
        theta = xp.atleast_2d(xp.asarray(theta))
        As, ns = theta[:, proj.index_As], theta[:, proj.index_ns]
        physical = xp.stack([inputs[name] for name in GP_INPUTS], axis=-1)
        if proj.lace_state is not None:
            from .lace_gp import evaluate_coefficients, normalization

            # LaCE GP: basis coefficients (returned as "arinyo"), no P3D
            coefficients = evaluate_coefficients(physical, proj.lace_state, xp=xp)
            p1d = xp.exp(xp.einsum("bzc,zkc->bzk", coefficients, proj.lace_basis)) * normalization(
                inputs["mF"], proj.lace_mF_grid, proj.lace_norm, xp=xp)
            return coefficients, None, p1d
        if proj.arinyo_histories is not None:
            # arinyo_direct: the coefficients are the fitted histories
            arinyo = evaluate_arinyo_histories(proj.arinyo_histories, theta, physical.shape[1], xp)
            labels = tuple(name for name, _, _ in proj.arinyo_histories)
        else:
            arinyo = evaluate_numerical(physical, proj.gp_state, xp=xp)
            labels = tuple(proj.gp_state.output_labels)
        coefficient = {name: arinyo[..., i][..., None, None] for i, name in enumerate(labels)}
        scale = primordial_power_scaling(
            proj.k3d[None], As=As[:, None, None, None], ns=ns[:, None, None, None],
            fid_As=proj.fid_As, fid_ns=proj.fid_ns, pivot_scalar=proj.pivot_scalar, xp=xp)
        lin_p = proj.fid_linP[None] * scale
        d_nl = arinyo_nonlinear_correction(
            lin_p, proj.k3d[None], proj.mu[None], coefficient["q1"], coefficient["q2"],
            coefficient["kvav"], coefficient["av"], coefficient["bv"], coefficient["kp"], xp=xp)
        p3d = arinyo_p3d_terms(lin_p, proj.growth_rate[None, :, None, None], proj.mu[None],
                               coefficient["bias"], coefficient["bias_eta"], d_nl)[0]
        p1d = P1DIntegratorKMu.integrate(p3d, proj.k3d[None], proj.weights[None], xp=xp)
        return arinyo, p3d, p1d

    def forward(theta, return_p3d=False):
        theta = xp.atleast_2d(xp.asarray(theta))
        inputs, star = emulator_inputs(theta)
        admissible = xp.ones(theta.shape[0], dtype=bool)
        for name in GP_INPUTS:
            good = xp.isfinite(inputs[name])
            if name == "mF":
                good = good & (inputs[name] > 0) & (inputs[name] < 1)
            elif name != "n_p":
                good = good & (inputs[name] > 0)
            admissible = admissible & xp.all(good, axis=-1)
        gp_inputs = inputs if safe_inputs is None else {
            name: xp.where(admissible[:, None], inputs[name], safe_inputs[name][None, :])
            for name in GP_INPUTS}
        arinyo, p3d, p1d_Mpc = projected(theta, gp_inputs)
        p1d_kms = p1d_Mpc * proj.M[None, :, None]
        good = xp.isfinite(p1d_kms) & (p1d_kms > 0)
        p1d_valid = xp.all(good, axis=(1, 2))
        safe = xp.where(good, p1d_kms, 1.0)
        lead = proj.data_keys[0]
        fine_lya = [xp.exp(xp.log(safe[:, iu, :]) @ proj.interpolation[iz].T)
                    for iz, iu in enumerate(proj.group_slices[lead])]
        fine = observe(theta, fine_lya, gp_inputs["mF"])
        binned = {key: [row @ w.T for row, w in zip(fine[key], proj.rebin[key])] for key in proj.data_keys}
        out = {"emulator_inputs": inputs, "inputs_admissible": admissible, "arinyo": arinyo, "P1D_Mpc": p1d_Mpc,
               "p1d_valid": p1d_valid, "fine_lya": fine_lya, "fine": fine, "binned": binned,
               "blob": {"Delta2_star": star["Delta2_star"], "n_star": star["n_star"]}}
        if return_p3d:
            out["P3D_Mpc"] = p3d
        return out

    return forward
