"""Prepared filtering scale (``kF_filt_Mpc``, forest_mpg7 input) of the NumPy/JAX forward model.

The sigT history is frozen at the Gauss--Legendre nodes of
:func:`forestflow.emulator.filtering.filtering_quadrature` (and at
``z_hold``), the background factor at the fiducial cosmology (the prepared
model has a fixed background). Same values as
:func:`cup1d.theory.emulator_inputs.filtering_input`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .backend import Backend


@dataclass(frozen=True)
class PreparedFiltering:
    history: object       # PreparedHistory of sigT_kms at z_nodes.ravel() + [z_hold]
    weights: object       # (n_z, n_nodes)
    weight_hold: object   # (n_z,)
    factor: float
    n_z: int
    n_nodes: int


def prepare_filtering(theory, z, free_names, backend: Backend, n_nodes=None):
    from forestflow.emulator import filtering

    from cup1d.theory.emulator_inputs import filtering_factor

    from .observation import _frozen, prepare_history

    q = filtering.filtering_quadrature(np.asarray(z, dtype=float), filtering.N_NODES if n_nodes is None else n_nodes)
    z_all = np.r_[q.z_nodes.reshape(-1), q.z_hold]
    model = theory.model_igm.models["T_model"]
    fid = np.asarray(model.fid_interp["sigT_kms"](z_all), dtype=float)
    history = prepare_history(model, "sigT_kms", z_all, list(free_names), backend, fiducial=fid)
    return PreparedFiltering(history, _frozen(q.weights, backend), _frozen(q.weight_hold, backend),
                             filtering_factor(theory.fid_cosmo["cosmo"]), q.z_nodes.shape[0], q.z_nodes.shape[1])


def evaluate_filtering(prepared: PreparedFiltering, theta, xp):
    """``kF_filt_Mpc`` ``(n_batch, n_z)`` for ``theta`` ``(n_batch, n_free)``."""
    from .observation import _constant_width, evaluate_history

    n_all = prepared.n_z * prepared.n_nodes + 1
    sig = _constant_width(prepared.history, n_all, xp, evaluate_history(prepared.history, theta, xp))
    s2 = sig * sig
    nodes = s2[:, :-1].reshape((s2.shape[0], prepared.n_z, prepared.n_nodes))
    integral = xp.sum(prepared.weights[None] * nodes, axis=-1) + prepared.weight_hold[None, :] * s2[:, -1:]
    return (prepared.factor * integral) ** -0.5
