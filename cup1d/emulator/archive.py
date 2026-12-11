from lace.archive import gadget_archive, nyx_archive


def set_archive(training_set="Pedersen21"):
    """Construct the simulation archive for a supported training set.

    Parameters
    ----------
    training_set : str, default="Pedersen21"
        ``"Pedersen21"``, ``"Cabayol23"`` or ``"Cabayol23_fixp3d"`` selects an
        MP-Gadget archive. Use ``"Cabayol23_fixp3d"``: ``"Cabayol23"`` has a bug
        in its P3D (P1D and IGM parameters are the same in both).
        Any label containing ``"Nyx"`` selects a Nyx archive of that version,
        given as the file stem (``"models_Nyx_Sept2025_..."``) or as the LaCE
        version (``"Sept2025_..."``).

    Returns
    -------
    lace.archive.gadget_archive.GadgetArchive or lace.archive.nyx_archive.NyxArchive
        Archive selected by ``training_set``.

    Raises
    ------
    ValueError
        If the label is neither an MPG set nor contains ``"Nyx"``. Callers
        should use :func:`cup1d.configuration.args.get_training_set`.
    """
    if "Nyx" in training_set:
        # NyxArchive prepends "models_Nyx_" to the version: strip it from a
        # file-stem label, or the file becomes models_Nyx_models_Nyx_...hdf5
        version = training_set.removeprefix("models_Nyx_")
        return nyx_archive.NyxArchive(nyx_version=version)
    if training_set in ["Pedersen21", "Cabayol23", "Cabayol23_fixp3d"]:
        return gadget_archive.GadgetArchive(postproc=training_set)
    raise ValueError(f"unknown training set {training_set!r}")
