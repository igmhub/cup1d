"""Derived quantities of a stored chain (``derived.npz``), computed after sampling.

emcee samples the log posterior only (no blobs). Once the chain is thinned,
every stored sample is evaluated in batches:

- ``Delta2_star``, ``n_star`` (blinded like the old blobs);
- at each emulator redshift ``z``: the emulator inputs ``Delta2_p``, ``n_p``,
  ``mF``, ``sigT_Mpc``, ``gamma``, ``kF_Mpc`` (comoving units; T0 and the
  km/s values are a conversion away at plotting time), and, for ForestFlow,
  the Arinyo coefficients (``bias``, ``bias_eta``, ``q1``, ``q2``, ``kvav``,
  ``av``, ``bv``, ``kp``: the GP mean of ``forest_mpg_gp``, the fitted
  histories of ``arinyo_direct``) and ``beta = bias_eta f / bias`` (``f``,
  the growth rate of the fixed background, is stored as ``growth_rate``);
- the same per-redshift quantities at the reference redshift(s) ``z_ref``
  (2.33, the effective redshift of the DESI Lya BAO), as ``<name>_ref``.

The large-scale biases of the Lya BAO convention are ``b_delta = bias`` and
``b_eta = bias_eta`` (:func:`arinyo_samples` returns them under those names).
Arrays are ``(steps, walkers)`` (``(steps, walkers, n_z)`` per redshift); the
per-redshift values are stored in float32 (``chain.npy`` keeps float64).
In a blinded run ``Delta2_p`` and ``n_p`` get the same additive offsets as
``Delta2_star`` and ``n_star`` (otherwise they would reveal them).
Chains saved before 2026-12-18 lack ``beta`` and the ``_ref`` arrays:
:func:`recompute_derived` adds them without resampling.

:func:`load_star_blobs` is the one reader of the star parameters of a chain
folder: ``derived.npz``, or ``blobs.npy`` for chains written before
2026-12-15 (the DR1 paper chain among them).
"""

import os

import numpy as np

STAR = ("Delta2_star", "n_star")
STAR_ALL = ("Delta2_star", "n_star", "alpha_star")  # alpha_star when the running is free
EMULATOR_INPUTS = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc", "kF_filt_Mpc",
                   "u0_eV_per_mp")  # the last two: forest_mpg7* only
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
    out = {"z": np.asarray(parts["z"], dtype=float)}
    blind = getattr(fitter.like, "blind", None)
    if blind is not None and not getattr(blind, "is_blinded", True):
        blind = None  # zero offsets (simulations, forecasts): not a blinded run
    star = {name: values.reshape(shape) for name, values in parts["star"].items()}
    if blind:
        from cup1d.utils import blinding

        blinding.apply_blinding(blind, star)
    out.update(star)
    tables = [("", parts["per_z"], parts["growth_rate"])]
    if parts.get("z_ref") is not None:
        out["z_ref"] = np.asarray(parts["z_ref"], dtype=float)
        tables.append(("_ref", parts["per_z_ref"], parts["growth_rate_ref"]))
    for suffix, per_z, growth in tables:
        linear = {"Delta2_star": per_z["Delta2_p"], "n_star": per_z["n_p"]}
        if blind:
            # same offsets as Delta2_star and n_star
            blinding.apply_blinding(blind, linear)
        per_z["Delta2_p"], per_z["n_p"] = linear["Delta2_star"], linear["n_star"]
        out["growth_rate" + suffix] = np.asarray(growth, dtype=float)
        if "bias" in per_z and "bias_eta" in per_z:
            per_z["beta"] = per_z["bias_eta"] * np.asarray(growth, dtype=float)[None, :] / per_z["bias"]
        for name, values in per_z.items():
            out[name + suffix] = values.reshape(shape + values.shape[1:]).astype(np.float32)
    out["arinyo_labels"] = np.asarray(parts["labels"], dtype=str)
    log(f"derived quantities of {flat.shape[0]} samples at {len(out['z'])} redshifts"
        + (f" and z_ref = {out['z_ref']}" if "z_ref" in out else "") + ": "
        + ", ".join(name for name in out if name not in ("z", "z_ref", "arinyo_labels")
                    and not name.endswith("_ref"))
        + (" (blinded)" if blind else ""))
    return out


def _derived_jax(compiled, flat):
    star = {name: [] for name in STAR}
    per_z, per_ref = {}, {}
    z = labels = None
    last = None
    for start in range(0, len(flat), CHUNK):
        block = flat[start: start + CHUNK]
        n = len(block)
        if n < CHUNK and start > 0:  # same shape: no second compilation
            block = np.concatenate([block, np.repeat(block[-1:], CHUNK - n, axis=0)])
        out, z, labels = compiled.derived_batch(block)
        last = out
        for name in STAR:
            star[name].append(np.asarray(out["star"][name])[:n])
        _collect(per_z, out["emulator_inputs"], out["arinyo"], labels, n)
        if "reference" in out:
            _collect(per_ref, out["reference"]["emulator_inputs"], out["reference"]["arinyo"], labels, n)
    result = {"z": z, "labels": labels, "star": {k: np.concatenate(v) for k, v in star.items()},
              "per_z": {k: np.concatenate(v) for k, v in per_z.items()},
              "growth_rate": np.asarray(last["growth_rate"], dtype=float)}
    if "reference" in last:
        result.update(z_ref=np.asarray(last["reference"]["z"], dtype=float),
                      per_z_ref={k: np.concatenate(v) for k, v in per_ref.items()},
                      growth_rate_ref=np.asarray(last["reference"]["growth_rate"], dtype=float))
    return result


def _collect(store, inputs, arinyo, labels, n):
    """Append the first ``n`` rows of the emulator inputs and Arinyo coefficients to ``store``."""
    for name in EMULATOR_INPUTS:
        if name in inputs:
            store.setdefault(name, []).append(np.asarray(inputs[name])[:n])
    arinyo = np.asarray(arinyo)[:n]
    for i, label in enumerate(labels):
        store.setdefault(label, []).append(arinyo[..., i])


def _numpy_arinyo(emulator, state, emu_call):
    """Arinyo coefficients ``{label: (n_batch, n_z)}`` of NumPy emulator inputs (empty for LaCE)."""
    from cup1d.emulator.arinyo_direct import ARINYO_LABELS

    if getattr(emulator, "label", None) == "arinyo_direct":
        return {label: np.asarray(emu_call[label], dtype=float) for label in ARINYO_LABELS}
    if state is None:
        return {}
    from forestflow.emulator.arinyo_gp_numerics import evaluate_numerical

    physical = np.stack([np.asarray(emu_call[name], dtype=float) for name in state.input_labels], axis=-1)
    arinyo = np.asarray(evaluate_numerical(physical, state, xp=np))
    return {label: arinyo[..., i] for i, label in enumerate(state.output_labels)}


def _derived_numpy(fitter, flat):
    from cup1d.numerics.projection import Z_REF

    like, theory = fitter.like, fitter.like.theory
    names = list(like.free_params)
    z = np.asarray(like._union_emulator_grid()[0], dtype=float)
    z_ref = np.asarray(Z_REF, dtype=float)
    state, labels = None, ()
    emulator = getattr(theory, "emulator", None)
    if getattr(emulator, "label", None) == "arinyo_direct":
        from cup1d.emulator.arinyo_direct import ARINYO_LABELS

        labels = ARINYO_LABELS
    else:
        try:
            state = emulator.model.emulator.numerical_state(xp=np)
            labels = tuple(state.output_labels)
        except AttributeError:  # not ForestFlow: no Arinyo coefficients
            pass
    blob_names = tuple(getattr(theory, "blob_names", STAR))
    star = {name: [] for name in blob_names if name in STAR_ALL}
    per_z, per_ref = {}, {}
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
        ref_call = theory.get_emulator_calls(z_ref, like_params=columns, return_dkms_diMpc=False)
        for store, call in ((per_z, emu_call), (per_ref, ref_call)):
            for name in EMULATOR_INPUTS:
                if name in call:
                    store.setdefault(name, []).append(np.asarray(call[name], dtype=float))
            for label, values in _numpy_arinyo(emulator, state, call).items():
                store.setdefault(label, []).append(values)
    cosmo = theory.fid_cosmo["cosmo"]
    return {"z": z, "labels": labels, "star": {k: np.concatenate(v) for k, v in star.items()},
            "per_z": {k: np.concatenate(v) for k, v in per_z.items()},
            "growth_rate": np.asarray(cosmo.get_growth_rate(z), dtype=float),
            "z_ref": z_ref, "per_z_ref": {k: np.concatenate(v) for k, v in per_ref.items()},
            "growth_rate_ref": np.asarray(cosmo.get_growth_rate(z_ref), dtype=float)}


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


ARINYO_SAMPLE_NAMES = ("bias", "bias_eta", "q1", "q2", "kvav", "av", "bv", "kp", "beta")


def arinyo_samples(derived, reference=False):
    """Arinyo coefficients and large-scale biases of a ``derived.npz`` dict.

    Parameters
    ----------
    derived : mapping
        :func:`load_derived` output.
    reference : bool, default False
        The reference redshifts ``z_ref`` (2.33) instead of the emulator redshifts.

    Returns
    -------
    dict or None
        ``z`` and, each ``(steps, walkers, n_z)``: the eight coefficients,
        ``beta``, and the Lya BAO names ``b_delta`` (= ``bias``) and ``b_eta``
        (= ``bias_eta``). None if the chain has no Arinyo coefficients.
    """
    suffix = "_ref" if reference else ""
    if "bias" + suffix not in derived:
        return None
    out = {"z": np.asarray(derived["z" + suffix], dtype=float)}
    for name in ARINYO_SAMPLE_NAMES:
        if name + suffix in derived:
            out[name] = np.asarray(derived[name + suffix])
    if "beta" not in out and "growth_rate" + suffix in derived:
        out["beta"] = out["bias_eta"] * np.asarray(derived["growth_rate" + suffix]) / out["bias"]
    out["b_delta"], out["b_eta"] = out["bias"], out["bias_eta"]
    return out


def recompute_derived(results, backend="auto", log=print):
    """Recompute ``derived.npz`` of a saved chain from its stored samples (no resampling).

    Adds the quantities that older chains lack (``beta``, the ``z_ref``
    arrays). The stored ``Delta2_star``/``n_star`` must be reproduced (checked,
    to 1e-6): the new file then replaces the old one.

    Parameters
    ----------
    results : str or Path
        ``sampler_results.npy`` or the chain folder holding it.
    backend : {"auto", "jax", "numpy"}
        Backend of the evaluation (JAX: compiled, fast on CPU too).

    Returns
    -------
    dict
        The new derived quantities.
    """
    from pathlib import Path

    from cup1d.inference.analysis import Analysis

    results = Path(results)
    if results.is_dir():
        results = results / "sampler_results.npy"
    folder = results.parent
    analysis = Analysis.from_results(str(results))
    fitter = analysis.fitter
    fitter.set_numerical_backend(backend)
    old = load_derived(str(folder))
    new = derived_quantities(fitter, fitter.chain, log=log)
    if old is not None:
        for name in STAR:
            if name in old:
                diff = np.max(np.abs(np.asarray(new[name]) - np.asarray(old[name])))
                if not diff < 1e-6:
                    raise ValueError(f"{name} differs from the stored derived.npz by {diff:.2e}: not replaced")
    save_derived(str(folder / "derived.npz"), new)
    log(f"wrote {folder / 'derived.npz'}")
    return new
