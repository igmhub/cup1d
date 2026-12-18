def set_free_likelihood_parameters(args, emulator_label="lace_mpg"):
    """Build the ordered free-parameter list for a configured likelihood.

    Parameters
    ----------
    args : cup1d.configuration.args.Args
        Configuration defining fixed cosmology and IGM, contaminant, and
        systematic parameter families and node counts.
    emulator_label : str, default='lace_mpg'
        Emulator label. Nyx labels permit ``nrun`` when ``vary_alphas`` is
        enabled; other labels vary only ``As`` and ``ns``.

    Returns
    -------
    list of str
        Cosmology parameters followed by indexed IGM (``arinyo_direct``: Arinyo,
        ``fid_arinyo``), contaminant, and systematic parameter names in
        configuration order.
    """

    # cosmology
    if args.fix_cosmo:
        free_parameters = []
    else:
        if args.vary_alphas and (
            ("nyx" in emulator_label) | ("Nyx" in emulator_label)
        ):
            free_parameters = ["As", "ns", "nrun"]
        else:
            free_parameters = ["As", "ns"]

    if emulator_label == "arinyo_direct":
        # the Arinyo coefficients replace the IGM parameters (fixed fiducial IGM:
        # the mean flux of the metal contaminants)
        for key in args.arinyo_params:
            for ii in range(args.fid_arinyo["n_" + key]):
                free_parameters.append(f"{key}_{ii}")
    else:
        # IGM
        for key in args.igm_params:
            for ii in range(args.fid_igm["n_" + key]):
                free_parameters.append(f"{key}_{ii}")

    # Contaminants
    for key in args.cont_params:
        for ii in range(args.fid_cont["n_" + key]):
            free_parameters.append(f"{key}_{ii}")

    # Systematics
    for key in args.syst_params:
        for ii in range(args.fid_syst["n_" + key]):
            free_parameters.append(f"{key}_{ii}")

    return free_parameters


def true_free_parameters(args, free_parameters):
    """Free parameters that set up the true theory of synthetic data.

    The true models are built with the free parameters of the fit for the cosmology and the IGM,
    but every contaminant or systematic family that the truth configures (``n_<family>`` in
    ``true_cont`` / ``true_syst``) gets the truth's own number of coefficients. Before 2026-12-18
    the true families took the node count of the fit, so a truth with more nodes than the fit
    (e.g. two nodes against one) was silently reduced to its last node value.

    Parameters
    ----------
    args : cup1d.configuration.args.Args
        Configuration with ``true_cont`` and ``true_syst``.
    free_parameters : list of str
        Free parameters of the fit.

    Returns
    -------
    list of str
    """
    from cup1d.utils.utils import split_string

    out = list(free_parameters)
    for section in (getattr(args, "true_cont", None), getattr(args, "true_syst", None)):
        for key, n in (section or {}).items():
            if not key.startswith("n_") or n is None:
                continue
            family = key[2:]
            out = [p for p in out if split_string(p)[0] != family]
            out += [f"{family}_{i}" for i in range(int(n))]
    return out
