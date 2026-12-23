import numpy as np

from cup1d.models.contaminants.model_contaminants import Contaminants
from cup1d.models.contaminants.model_systematics import Systematics
from cup1d.models.igm.model_igm import IGM
from cup1d.theory.theory import Theory
from cup1d.emulator.factory import as_emulator


def set_theory(
    args,
    emulator,
    free_parameters,
    use_hull=True,
    fid_or_true="fid",
    zs=None,
):
    """Construct a configured theory model for fiducial or synthetic data.

    Parameters
    ----------
    args : cup1d.configuration.args.Args
        Analysis configuration supplying fiducial/true models and priors.
    emulator : object
        P1D emulator compatible with :class:`cup1d.theory.theory.Theory`.
    free_parameters : sequence of str
        Parameter names enabled in IGM, contaminant, and systematic models.
    use_hull : bool, default: True
        Enable emulator-domain hull checks in the constructed theory.
    fid_or_true : {"fid", "true"}, default: "fid"
        Select fiducial or synthetic-truth model settings.
    zs : array_like, optional
        Redshifts used for cosmology and fiducial IGM initialization (the
        data redshifts). They must lie inside the redshift domain of the
        emulator (:meth:`cup1d.emulator.factory.Emulator.check_redshifts`).
        If omitted, a 2.0-4.5 grid is used and not checked.

    Returns
    -------
    cup1d.theory.theory.Theory
        Initialized theory model.

    Raises
    ------
    ValueError
        If ``fid_or_true`` is neither ``"fid"`` nor ``"true"``, or ``zs`` is
        outside the redshift domain of the emulator.
    """

    if zs is None:
        zs = np.arange(2.0, 4.51, 0.1)
    else:
        # the same redshift coverage check as the Cobaya theory
        as_emulator(emulator).check_redshifts(zs)

    if fid_or_true == "fid":
        pars_igm = args.fid_igm
        pars_cont = args.fid_cont
        pars_syst = args.fid_syst
        cosmo_label = args.fid_cosmo_label
    elif fid_or_true == "true":
        pars_igm = args.true_igm
        # the filtering or heating history of the label_kF simulation, unscaled, for emulators that sample it: the
        # last coefficient of the pivot polynomial is the constant (a scalar would fill all of them)
        extra = {"kF_filt_kms": "kF_filt_Mpc", "u0_eV_per_mp": "u0_eV_per_mp"}
        for family, name in extra.items():
            if family in args.fid_igm and name in getattr(as_emulator(emulator), "emu_params", ()):
                pars_igm = {**pars_igm, family: [0.0, 0.0, 0.0, 1.0]}
        pars_cont = args.true_cont
        pars_syst = args.true_syst
        cosmo_label = args.true_cosmo_label
    else:
        raise ValueError("fid_or_true must be 'fid' or 'true'")

    model_igm = IGM(free_param_names=free_parameters, pars_igm=pars_igm)
    if as_emulator(emulator).label == "arinyo_direct":
        if use_hull:
            raise ValueError("emulator_label arinyo_direct has no training hull: set use_hull: false")
        # the Arinyo coefficients as fitted histories; the IGM stays at its
        # fiducial (only the mean flux is used, by the metal contaminants)
        from cup1d.models.arinyo import ArinyoHistories

        pars_arinyo = dict(args.fid_arinyo)
        pars_arinyo.setdefault("z_range", (float(np.min(zs)), float(np.max(zs))))
        model_igm.models["A_model"] = ArinyoHistories(free_param_names=free_parameters,
                                                      pars_arinyo=pars_arinyo)

    model_cont = Contaminants(
        free_param_names=free_parameters,
        pars_cont=pars_cont,
        ic_correction=args.ic_correction,
    )

    model_syst = Systematics(free_param_names=free_parameters, pars_syst=pars_syst)

    emulator = as_emulator(emulator)
    if fid_or_true == "true" and emulator.forestflow:
        # the truth gets its own copy: set_cosmology below must not change
        # the cosmology of the fiducial theory sharing the emulator (the
        # trained model itself is shared, read only)
        emulator = emulator.independent_copy()

    theory = Theory(
        emulator=emulator,
        model_igm=model_igm,
        model_cont=model_cont,
        model_syst=model_syst,
        use_hull=use_hull,
        hull_margin=getattr(args, "hull_margin", 0.05),
        # reject points outside the training hull, or only count them
        hull_reject=bool(getattr(args, "hull_reject", True)),
        hull_extend=getattr(args, "hull_extend", None),
        use_star_priors=args.use_star_priors,
        z_star=args.z_star,
        kp_kms=args.kp_kms,
        cosmo_priors=args.cosmo_priors,
        cosmo_prior_nsigma=getattr(args, "cosmo_prior_nsigma", None),
        cosmo_prior_expansion=args.cosmo_prior_expansion,
        nrun_prior_half_width=args.nrun_prior_half_width,
        resolution_correction=getattr(args, "emu_resolution_correction", None),
    )
    theory.set_fid_cosmo(np.unique(zs), cosmo_label=cosmo_label)

    theory.model_igm.set_fid_igm(np.unique(zs))

    if theory.emulator.forestflow:
        # the theory's fiducial cosmology itself (no second CAMB run; the
        # rescaled cosmologies of the theory then use ForestFlow's cache)
        theory.emulator.set_cosmology(theory.fid_cosmo["cosmo"])

    return theory
