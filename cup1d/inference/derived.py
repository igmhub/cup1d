"""Derived quantities of a stored chain (``derived.npz``), computed after sampling.

emcee samples the log posterior only (no blobs). Once the chain is thinned,
every stored sample is evaluated in batches:

- ``Delta2_star``, ``n_star`` (blinded like the old blobs);
- at each emulator redshift ``z``: the emulator inputs ``Delta2_p``, ``n_p``,
  ``mF``, ``sigT_Mpc``, ``gamma``, ``kF_Mpc`` (comoving units; T0 and the
  km/s values are a conversion away at plotting time), and, for ForestFlow,
  the GP mean of the Arinyo coefficients (``bias``, ``bias_eta``, ``q1``,
  ``q2``, ``kvav``, ``av``, ``bv``, ``kp``).

Arrays are ``(steps, walkers)`` (``(steps, walkers, n_z)`` per redshift); the
per-redshift values are stored in float32 (``chain.npy`` keeps float64).
In a blinded run ``Delta2_p`` and ``n_p`` get the same additive offsets as
``Delta2_star`` and ``n_star`` (otherwise they would reveal them).

:func:`load_star_blobs` is the one reader of the star parameters of a chain
folder: ``derived.npz``, or ``blobs.npy`` for chains written before
2026-12-15 (the DR1 paper chain among them).
"""

import os

import numpy as np

STAR = ("Delta2_star", "n_star")
STAR_ALL = ("Delta2_star", "n_star", "alpha_star")  # alpha_star when the running is free
EMULATOR_INPUTS = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
CHUNK = 8192


def derived_quantities(fitter, chain, log=print):
    """Derived quantities of the unit-cube samples ``chain`` ``(steps, walkers, ndim)``.

    Returns a dict ready for :func:`save_derived`.
    """
    chain = np.asarray(chain, dtype=float)
    shape = chain.shape[:-1]
    flat = chain.reshape(-1, chain.shape[-1])
    compiled = getattr(fitter, "compiled_residuals", None)
    if compiled is not None:
        parts = _derived_jax(compiled, flat)
    else:
        parts = _derived_numpy(fitter, flat)
    z, labels, star, per_z = parts
    out = {"z": np.asarray(z, dtype=float)}
    blind = getattr(fitter.like, "blind", None)
    if blind is not None and not getattr(blind, "is_blinded", True):
        blind = None  # zero offsets (simulations, forecasts): not a blinded run
    star = {name: values.reshape(shape) for name, values in star.items()}
    if blind:
        from cup1d.utils import blinding

        blinding.apply_blinding(blind, star)
    out.update(star)
    linear = {"Delta2_star": per_z["Delta2_p"], "n_star": per_z["n_p"]}
    if blind:
        # same offsets as Delta2_star and n_star
        blinding.apply_blinding(blind, linear)
    per_z["Delta2_p"], per_z["n_p"] = linear["Delta2_star"], linear["n_star"]
    for name, values in per_z.items():
        out[name] = values.reshape(shape + values.shape[1:]).astype(np.float32)
    out["arinyo_labels"] = np.asarray(labels, dtype=str)
    log(f"derived quantities of {flat.shape[0]} samples at {len(out['z'])} redshifts: "
        + ", ".join(name for name in out if name not in ("z", "arinyo_labels"))
        + (" (blinded)" if blind else ""))
    return out


def _derived_jax(compiled, flat):
    star = {name: [] for name in STAR}
    per_z = {}
    z = labels = None
    for start in range(0, len(flat), CHUNK):
        block = flat[start: start + CHUNK]
        n = len(block)
        if n < CHUNK and start > 0:  # same shape: no second compilation
            block = np.concatenate([block, np.repeat(block[-1:], CHUNK - n, axis=0)])
        out, z, labels = compiled.derived_batch(block)
        for name in STAR:
            star[name].append(np.asarray(out["star"][name])[:n])
        for name in EMULATOR_INPUTS:
            per_z.setdefault(name, []).append(np.asarray(out["emulator_inputs"][name])[:n])
        arinyo = np.asarray(out["arinyo"])[:n]
        for i, label in enumerate(labels):
            per_z.setdefault(label, []).append(arinyo[..., i])
    return (z, labels, {k: np.concatenate(v) for k, v in star.items()},
            {k: np.concatenate(v) for k, v in per_z.items()})


def _derived_numpy(fitter, flat):
    like, theory = fitter.like, fitter.like.theory
    names = list(like.free_params)
    z = np.asarray(like._union_emulator_grid()[0], dtype=float)
    state, labels = None, ()
    emulator = getattr(theory, "emulator", None)
    try:
        state = emulator.model.emulator.numerical_state(xp=np)
        labels = tuple(state.output_labels)
    except AttributeError:  # not ForestFlow: no Arinyo coefficients
        pass
    blob_names = tuple(getattr(theory, "blob_names", STAR))
    star = {name: [] for name in blob_names if name in STAR_ALL}
    per_z = {}
    for start in range(0, len(flat), CHUNK):
        block = flat[start: start + CHUNK]
        columns = {name: np.asarray(fitter.value_from_cube(name, block[:, i]), dtype=float)
                   for i, name in enumerate(names)}
        emu_call, blobs = theory.get_emulator_calls(z, like_params=columns, return_dkms_diMpc=False,
                                                    return_blob=True)
        blobs = np.asarray(blobs)
        for i, name in enumerate(blob_names):
            if name in star:
                star[name].append(blobs[:, i])
        for name in EMULATOR_INPUTS:
            if name in emu_call:
                per_z.setdefault(name, []).append(np.asarray(emu_call[name], dtype=float))
        if state is not None:
            from forestflow.emulator.arinyo_gp_numerics import evaluate_numerical

            physical = np.stack([np.asarray(emu_call[name], dtype=float) for name in EMULATOR_INPUTS], axis=-1)
            arinyo = np.asarray(evaluate_numerical(physical, state, xp=np))
            for i, label in enumerate(labels):
                per_z.setdefault(label, []).append(arinyo[..., i])
    return (z, labels, {k: np.concatenate(v) for k, v in star.items()},
            {k: np.concatenate(v) for k, v in per_z.items()})


def save_derived(path, derived):
    np.savez(path, **derived)


def star_blobs(derived):
    """Structured ``(steps, walkers)`` array of ``Delta2_star``, ``n_star`` (old blob layout)."""
    names = [name for name in STAR_ALL if name in derived]
    first = np.asarray(derived[names[0]])
    out = np.empty(first.shape, dtype=[(name, "f8") for name in names])
    for name in names:
        out[name] = derived[name]
    return out


def load_derived(folder):
    """``derived.npz`` of a chain folder as a dict, or None."""
    path = os.path.join(folder, "derived.npz")
    if not os.path.isfile(path):
        return None
    with np.load(path) as data:
        return {name: data[name] for name in data.files}


def load_star_blobs(folder, mmap_mode="r"):
    """Star parameters of a chain folder: ``derived.npz``, else the legacy ``blobs.npy``."""
    path = os.path.join(folder, "derived.npz")
    if os.path.isfile(path):
        with np.load(path) as data:
            return star_blobs({name: data[name] for name in STAR_ALL if name in data.files})
    return np.load(os.path.join(folder, "blobs.npy"), mmap_mode=mmap_mode, allow_pickle=True)


def has_star_samples(folder):
    """Whether a chain folder has star-parameter samples (``derived.npz`` or ``blobs.npy``)."""
    return any(os.path.isfile(os.path.join(folder, name)) for name in ("derived.npz", "blobs.npy"))
