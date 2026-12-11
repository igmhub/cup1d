"""Prepared fixed-background primordial rescaling for the DR1+hires model."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lace.cosmo.rescale_cosmology import primordial_power_scaling, primordial_summary_as_ns
from lace.cosmo.parameters import COSMOLOGY_PARAMETERS

from .backend import Backend


@dataclass(frozen=True)
class PreparedPrimordial:
    """Fiducial ``bc`` power, pivots, summaries and M(z) fixed at setup."""

    z: object
    k_iMpc: tuple[object, ...]
    fid_P_Mpc: tuple[object, ...]
    fid_Delta2_p: object
    fid_n_p: object
    fid_alpha_p: object
    fid_star: object
    dkms_dMpc: object
    fid_growth_rate: object
    emu_kp_Mpc: float
    star_kp_Mpc: float
    pivot_scalar: float
    fid_As: float
    fid_ns: float
    species: str


def prepare_primordial(theory, z, k_iMpc, backend: Backend, species="bc",
                       free_parameter_names=None):
    """Cache exact baseline fiducial spectra and summaries on fixed grids.

    All calls to the LaCE cosmology and CAMB occur here. ``k_iMpc`` is one
    fixed positive array per redshift; ragged lengths are retained as a tuple.
    """
    if species != "bc":
        raise ValueError("DR1+hires ForestFlow uses the bc linear-power species")
    if free_parameter_names is not None:
        cosmological = tuple(name for name in free_parameter_names if name in COSMOLOGY_PARAMETERS)
        if cosmological != ("As", "ns"):
            raise ValueError(f"fixed-background JAX baseline requires free cosmology (As, ns), got {cosmological!r}")
    z = np.atleast_1d(np.asarray(z, dtype=float))
    rows = tuple(np.asarray(row, dtype=float).reshape(-1) for row in k_iMpc)
    if len(rows) != len(z) or any(np.any(row <= 0) or not np.all(np.isfinite(row)) for row in rows):
        raise ValueError("one positive finite k_iMpc row is required per redshift")
    fid = theory.fid_cosmo["cosmo"]
    fid_primordial = fid.get_primordial_params()
    if not np.isclose(fid.CAMBparams.InitPower.pivot_scalar, 0.05, rtol=0, atol=1e-12):
        raise ValueError("baseline requires CAMB primordial pivot 0.05/Mpc")
    summaries = [fid.get_linP_Mpc_params(float(zi), theory.emu_kp_Mpc, species=species) for zi in z]
    star = fid.get_linP_kms_params(theory.z_star, theory.kp_kms, species=species)
    M = np.asarray(fid.get_dkms_dMpc(z), dtype=float)
    growth = np.asarray(fid.compute_growth_rate(z), dtype=float)
    M_star = float(fid.get_dkms_dMpc(theory.z_star))
    xp = backend.xp
    def frozen(values):
        if backend.name == "jax":
            return xp.asarray(values)
        array = np.array(values, dtype=np.float64, copy=True)
        array.setflags(write=False)
        return array
    return PreparedPrimordial(
        frozen(z), tuple(frozen(row) for row in rows),
        tuple(frozen(fid.compute_linP_Mpc(float(zi), row, species=species)) for zi, row in zip(z, rows)),
        frozen([summary["Delta2_p"] for summary in summaries]),
        frozen([summary["n_p"] for summary in summaries]),
        frozen([summary["alpha_p"] for summary in summaries]),
        frozen([star["Delta2_star"], star["n_star"], star["alpha_star"]]),
        frozen(M), frozen(growth), float(theory.emu_kp_Mpc), float(theory.kp_kms * M_star),
        float(fid.CAMBparams.InitPower.pivot_scalar),
        float(fid_primordial["As"]), float(fid_primordial["ns"]), species,
    )


def build_primordial_evaluator(prepared: PreparedPrimordial, backend: Backend):
    """Bind a pure scalar/batch As/ns evaluator; no cosmology objects in calls."""
    xp = backend.xp

    def evaluate(As, ns):
        As, ns = xp.asarray(As), xp.asarray(ns)
        if As.shape != ns.shape or As.ndim > 1:
            raise ValueError("As and ns must be matching scalars or batch vectors")
        if As.ndim:
            amp, tilt = As[:, None], ns[:, None]
            summary_amp, summary_tilt = amp, tilt
        else:
            amp, tilt = As, ns
            summary_amp, summary_tilt = As, ns
        spectra = tuple(
            fid_power * primordial_power_scaling(
                k[None, :] if As.ndim else k, As=amp, ns=tilt,
                fid_As=prepared.fid_As, fid_ns=prepared.fid_ns,
                pivot_scalar=prepared.pivot_scalar, xp=xp,
            )
            for k, fid_power in zip(prepared.k_iMpc, prepared.fid_P_Mpc)
        )
        delta2, slope, alpha = primordial_summary_as_ns(
            fid_Delta2=prepared.fid_Delta2_p, fid_n=prepared.fid_n_p,
            fid_alpha=prepared.fid_alpha_p, kp_Mpc=prepared.emu_kp_Mpc,
            pivot_scalar=prepared.pivot_scalar, As=summary_amp,
            ns=summary_tilt, fid_As=prepared.fid_As, fid_ns=prepared.fid_ns, xp=xp,
        )
        star_delta2, star_slope, star_alpha = primordial_summary_as_ns(
            fid_Delta2=prepared.fid_star[0], fid_n=prepared.fid_star[1],
            fid_alpha=prepared.fid_star[2], kp_Mpc=prepared.star_kp_Mpc,
            pivot_scalar=prepared.pivot_scalar, As=As, ns=ns,
            fid_As=prepared.fid_As, fid_ns=prepared.fid_ns, xp=xp,
        )
        return spectra, {"Delta2_p": delta2, "n_p": slope, "alpha_p": alpha}, \
            {"Delta2_star": star_delta2, "n_star": star_slope, "alpha_star": star_alpha}

    return evaluate
