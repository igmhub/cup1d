## Dictionary to convert likelihood parameters into latex strings
param_dict = {
    "Delta2_p": r"$\Delta^2_p$",
    "mF": r"$F$",
    "gamma": r"$\gamma$",
    "sigT_Mpc": r"$\sigma_T$",
    "kF_Mpc": r"$k_F$",
    "n_p": r"$n_p$",
    "Delta2_star": r"$\Delta^2_\star$",
    "delta2_star": r"$\Delta^2_\star$",
    "n_star": r"$n_\star$",
    "alpha_star": r"$\alpha_\star$",
    "g_star": r"$g_\star$",
    "f_star": r"$f_\star$",
    "H0": r"$H_0$",
    "mnu": r"$\Sigma m_\nu$",
    "As": r"$A_s$",
    "ns": r"$n_s$",
    "nrun": r"$n_\mathrm{run}$",
    "ombh2": r"$\omega_b$",
    "omch2": r"$\omega_c$",
    "cosmomc_theta": r"$\theta_{MC}$",
}

hcd_dict = ["LLS", "sub-DLA", "small DLA", "large DLA"]

for ii in range(11):
    param_dict["tau_eff_" + str(ii)] = r"$f_{\tau_{\rm eff_{" + str(ii) + "}}}$"
    # arinyo_direct coefficient histories (cup1d.models.arinyo)
    for _name, _tex in (("bias", r"b_\delta"), ("bias_eta", r"b_\eta"), ("q1", "q_1"), ("q2", "q_2"),
                        ("kvav", "k_v^{a_v}"), ("av", "a_v"), ("bv", "b_v"), ("kp", "k_p")):
        param_dict[f"{_name}_{ii}"] = rf"${_tex}\,[{ii}]$"
    param_dict["sigT_kms_" + str(ii)] = (
        r"$f_{\sigma_{\rm T_{" + str(ii) + "}}}$"
    )
    param_dict["gamma_" + str(ii)] = r"$f_{\gamma_{" + str(ii) + r"}}$"
    param_dict["kF_kms_" + str(ii)] = r"$f_{{{k_F}_{" + str(ii) + r"}}}$"
    param_dict["kF_filt_kms_" + str(ii)] = r"$f_{k_{F,\rm filt}," + str(ii) + r"}$"
    param_dict["u0_eV_per_mp_" + str(ii)] = r"$f_{u_0," + str(ii) + r"}$"
    param_dict["R_coeff_" + str(ii)] = r"$f_\mathrm{res_{" + str(ii) + r"}}$"
    param_dict["ln_SN_" + str(ii)] = r"$\log \mathrm{SN}_" + str(ii) + r"$"
    param_dict["ln_AGN_" + str(ii)] = r"$\log \mathrm{AGN}_" + str(ii) + r"$"
    for jj in range(1, 5):
        param_dict["HCD_damp" + str(jj) + "_" + str(ii)] = (
            r"$f^\mathrm{HCD}_{{\rm "
            + hcd_dict[jj - 1]
            + "}_"
            + str(ii)
            + r"}$"
        )
    param_dict["HCD_const_" + str(ii)] = r"$c_{{\rm HCD}_" + str(ii) + r"}$"
    # Kaiser silicon model: ln|b| per line, beta and ln(sigma) per species
    for line, label in (("SiIII", r"SiIII"), ("SiIIa", r"SiIIa"), ("SiIIb", r"SiIIb"),
                        ("SiIIc", r"SiIIc")):
        param_dict["b_" + line + "_" + str(ii)] = (
            r"$\ln|b_{\rm " + label + "}|_" + str(ii) + r"$"
        )
    for species in ("SiIII", "SiII"):
        param_dict["beta_" + species + "_" + str(ii)] = (
            r"$\beta_{\rm " + species + "," + str(ii) + r"}$"
        )
        param_dict["sig_" + species + "_" + str(ii)] = (
            r"$\ln\sigma_{\rm " + species + "," + str(ii) + r"}$"
        )
    param_dict["f_SiIIxSiII_" + str(ii)] = r"$\ln f_{\rm SiII\times SiII," + str(ii) + r"}$"
    param_dict["sig_SiIIxSiII_" + str(ii)] = (
        r"$\ln\sigma_{\rm SiII\times SiII," + str(ii) + r"}$"
    )


metal_lines = [
    "Lya_SiIII",
    "Lya_SiII",
    "SiIIa_SiIIb",
    "SiIIa_SiIII",
    "SiIIb_SiIII",
    "CIVa_CIVb",
    "MgIIa_MgIIb",
]
metal_lines_latex_out = {
    "Lya_SiIII": r"$\mathrm{Ly}\alpha-\mathrm{SiIII}$",
    "Lya_SiII": r"$\mathrm{Ly}\alpha-\mathrm{SiII}$",
    "Lya_SiIIa": r"$\mathrm{Ly}\alpha-\mathrm{SiIIa}$",
    "Lya_SiIIb": r"$\mathrm{Ly}\alpha-\mathrm{SiIIb}$",
    "Lya_SiIIc": r"$\mathrm{Ly}\alpha-\mathrm{SiIIc}$",
    "SiIIa_SiIIb": r"$\mathrm{SiIIa}_\mathrm{SiIIb}$",
    "SiIIa_SiIII": r"$\mathrm{SiIIa}_\mathrm{SiIII}$",
    "SiIIb_SiIII": r"$\mathrm{SiIIb}_\mathrm{SiIII}$",
    "SiII_SiIII": r"$\mathrm{SiII}_\mathrm{SiIII}$",
    "SiIIc_SiIII": r"$\mathrm{SiIIc}_\mathrm{SiIII}$",
    "CIVa_CIVb": r"$\mathrm{CIVa}_\mathrm{CIVb}$",
    "MgIIa_MgIIb": r"$\mathrm{MgIIa}_\mathrm{MgIIb}$",
}
metal_lines_latex = {
    "Lya_SiIII": r"\mathrm{Ly}\alpha-\mathrm{SiIII}",
    "Lya_SiII": r"\mathrm{Ly}\alpha-\mathrm{SiII}",
    "Lya_SiIIa": r"\mathrm{Ly}\alpha-\mathrm{SiIIa}",
    "Lya_SiIIb": r"\mathrm{Ly}\alpha-\mathrm{SiIIb}",
    "Lya_SiIIc": r"\mathrm{Ly}\alpha-\mathrm{SiIIc}",
    "SiIIa_SiIIb": r"\mathrm{SiII}-\mathrm{SiII}",
    # "SiIIa_SiIII": r"\mathrm{SiIIa}-\mathrm{SiIII}",
    # "SiIIb_SiIII": r"\mathrm{SiIIb}-\mathrm{SiIII}",
    "SiIIa_SiIII": r"\mathrm{SiIIa}",
    "SiIIb_SiIII": r"\mathrm{SiII}-\mathrm{SiIII}",
    "SiII_SiIII": r"\mathrm{SiII}-\mathrm{SiIII}",
    "SiIIc_SiIII": r"\mathrm{SiIIc}-\mathrm{SiIII}",
    "CIVa_CIVb": r"\mathrm{CIVa}-\mathrm{CIVb}",
    "MgIIa_MgIIb": r"\mathrm{MgIIa}-\mathrm{MgIIb}",
}
for metal_line in metal_lines:
    for ii in range(12):
        if (metal_line == "SiIIa_SiIII") | (metal_line == "SiIIb_SiIII"):
            param_dict["f_" + metal_line + "_" + str(ii)] = (
                r"$r_{{"
                # r"$\log f_{{"
                + metal_lines_latex[metal_line]
                + "}_"
                + str(ii)
                + "}$"
            )
        else:
            param_dict["f_" + metal_line + "_" + str(ii)] = (
                r"$f_{{"
                # r"$\log f_{{"
                + metal_lines_latex[metal_line]
                + "}_"
                + str(ii)
                + "}$"
            )
            param_dict["s_" + metal_line + "_" + str(ii)] = (
                r"$k_{{"
                # r"$\log s_{{"
                + metal_lines_latex[metal_line]
                + "}_"
                + str(ii)
                + "}$"
            )
        # param_dict["p_" + metal_line + "_" + str(ii)] = (
        #     r"$p(" + metal_lines_latex[metal_line] + "_" + str(ii) + ")$"
        # )

param_dict_rev = {v: k for k, v in param_dict.items()}

## List of all possibly free cosmology params for the truth array
## for chainconsumer plots
cosmo_params = [
    "Delta2_star",
    "n_star",
    "alpha_star",
    "f_star",
    "g_star",
    "cosmomc_theta",
    "H0",
    "mnu",
    "As",
    "ns",
    "nrun",
    "ombh2",
    "omch2",
]


## list of strings for blobs
blob_strings = [
    r"$\Delta^2_\star$",
    r"$n_\star$",
    r"$\alpha_\star$",
    r"$f_\star$",
    r"$g_\star$",
    r"$H_0$",
]
blob_strings_orig = [
    "Delta2_star",
    "n_star",
    "alpha_star",
    "f_star",
    "g_star",
    "H0",
]


def get_blob_values(blobs, names=None):
    """Extract named fitter-blob columns from dense or structured storage.

    Parameters
    ----------
    blobs : array_like
        Dense last-axis blob array or structured blob array.
    names : sequence of str, optional
        Requested names, defaulting to every stored field.

    Returns
    -------
    ndarray
        Extracted columns on a final named-field axis.

    Raises
    ------
    ValueError
        If an unstructured array is wider than the legacy layout or lacks a
        requested field.

    Notes
    -----
    Unstructured blobs with ``n`` columns hold the first ``n`` fields of
    :data:`blob_strings_orig`: ``(Delta2_star, n_star)``, plus
    ``alpha_star`` when the running is free, or all six legacy fields.
    """

    import numpy as np

    array = np.asarray(blobs)
    if array.dtype.names is not None:
        names = array.dtype.names if names is None else list(names)
        return np.stack([array[name] for name in names], axis=-1)
    n_columns = array.shape[-1]
    if n_columns > len(blob_strings_orig):
        raise ValueError(
            f"expected at most {len(blob_strings_orig)} blob columns; got {array.shape}"
        )
    stored = blob_strings_orig[:n_columns]
    names = stored if names is None else list(names)
    missing = [name for name in names if name not in stored]
    if missing:
        raise ValueError(f"blob fields {missing} not stored (columns: {stored})")
    indices = [stored.index(name) for name in names]
    return array[..., indices]


def get_blob_value(blobs, name):
    """Extract one named fitter-blob column from supported storage formats.

    Parameters
    ----------
    blobs : array_like
        Dense or structured fitter blobs.
    name : str
        Canonical blob field name.

    Returns
    -------
    ndarray
        Values for the requested field.
    """

    return get_blob_values(blobs, [name])[..., 0]

conv_strings = {
    "Delta2_star": r"$\Delta^2_\star$",
    "n_star": r"$n_\star$",
    "alpha_star": r"$\alpha_\star$",
}
