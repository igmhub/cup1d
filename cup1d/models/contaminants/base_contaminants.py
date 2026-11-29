import numpy as np
from cup1d.models.history import CoefficientHistories
from cup1d.utils.batch import as_columns


class Contaminant(CoefficientHistories):
    """Base model for redshift-dependent contaminant coefficient histories.

    Subclasses share parameter construction, fiducial interpolation, and
    coefficient evaluation while defining their physical P1D corrections.
    """

    def __init__(
        self,
        coeffs=None,
        list_coeffs=None,
        prop_coeffs=None,
        free_param_names=None,
        z_0=3.0,
        fid_vals=None,
        null_vals=None,
        z_max=None,
        flat_priors=None,
        Gauss_priors=None,
    ):
        """Initialize coefficient histories and their likelihood definitions.

        Parameters
        ----------
        coeffs : mapping, optional
            Fixed coefficient arrays for each family.
        list_coeffs : sequence of str
            Coefficient family names.
        prop_coeffs : mapping
            Per-family redshift interpolation and output-transform metadata.
        free_param_names : sequence of str, optional
            Free likelihood parameters. Required when ``coeffs`` is omitted.
        z_0 : float, default=3.0
            Pivot redshift for polynomial histories.
        fid_vals, null_vals, z_max, flat_priors, Gauss_priors : mapping, optional
            Family-specific defaults, nulling, redshift limits, and priors.

        Raises
        ------
        ValueError
            If required family metadata is missing or both/neither fixed
            coefficients and free parameter names are supplied.
        """
        # store input data
        self.list_coeffs = list_coeffs
        self.z_0 = z_0
        self.fid_vals = fid_vals
        self.null_vals = null_vals
        self.Gauss_priors = Gauss_priors
        self.flat_priors = flat_priors
        self.z_max = z_max

        # set prop_coeffs (only for interp, not pivot)
        self.prop_coeffs = {}
        for key in self.list_coeffs:
            try:
                self.prop_coeffs[key + "_otype"] = prop_coeffs[key + "_otype"]
            except KeyError:
                raise ValueError("must specify otype in prop_coeffs for:", key)
            try:
                self.prop_coeffs[key + "_ztype"] = prop_coeffs[key + "_ztype"]
            except KeyError:
                raise ValueError("must specify ztype in prop_coeffs for:", key)

            if prop_coeffs[key + "_ztype"].startswith("interp"):
                try:
                    self.prop_coeffs[key + "_znodes"] = prop_coeffs[
                        key + "_znodes"
                    ]
                except KeyError:
                    raise ValueError("must specify zs in prop_coeffs for:", key)

        self.coeffs = {}
        if coeffs is not None:
            if free_param_names is not None:
                raise ValueError(
                    "can not specify both coeffs and free_param_names"
                )
            self.n_pars = {}
            for key in self.list_coeffs:
                if key not in coeffs:
                    raise ValueError(f"Coeff not specified: {key}")
                self.coeffs[key] = coeffs[key]
                self.n_pars[key] = len(np.atleast_1d(coeffs[key]))
        else:
            if free_param_names is None:
                raise ValueError(
                    "must specify either coeffs or free_param_names"
                )

            self.set_coefficients(free_param_names)

        self.set_params()

    # def plot_contamination(
    #     self,
    #     z,
    #     k_ikms,
    #     mF=1,
    #     coeffs=None,
    #     plot_every_iz=1,
    #     cmap=None,
    #     dict_data=None,
    #     zrange=[0, 10],
    #     name=None,
    # ):
    #     """Plot the contamination model"""

    #     from matplotlib import pyplot as plt
    #     from cup1d.utils.utils import get_discrete_cmap

    #     # plot for fiducial value
    #     if coeffs is None:
    #         coeffs = self.coeffs
    #     else:
    #         for key in self.list_coeffs:
    #             if key not in coeffs:
    #                 coeffs[key] = self.coeffs[key]

    #     if cmap is None:
    #         cmap = get_discrete_cmap(len(z))

    #     # new to be updated!!!!
    #     hcd_model = HCD_Model_new2(coeffs=coeffs)

    #     cont = hcd_model.get_contamination(z, k_ikms)

    #     # cont = metal_model.get_contamination(
    #     #         np.array([z[ii]]), [k_use], mF[ii]
    #     #     )

    #     # if isinstance(cont, int):
    #     #     cont = np.ones_like(k_use)
    #     # else:
    #     #     if smooth_k == False:
    #     #         cont_data_res = func_rebin([z[ii]], [cont])[0]

    #     yrange = [1, 1]
    #     fig1, ax1 = plt.subplots(figsize=(8, 6))
    #     fig2, ax2 = plt.subplots(
    #         len(z), sharex=True, sharey=True, figsize=(8, len(z) * 4)
    #     )
    #     if len(z) == 1:
    #         ax2 = [ax2]

    #     for ii in range(0, len(z), plot_every_iz):
    #         if dict_data is not None:
    #             indz = np.argwhere(np.abs(dict_data["zs"] - z[ii]) < 1.0e-3)[
    #                 :, 0
    #             ]
    #             if len(indz) != 1:
    #                 continue
    #             else:
    #                 indz = indz[0]

    #         if (z[ii] > zrange[1]) | (z[ii] < zrange[0]):
    #             continue

    #         ax1.plot(
    #             k_ikms[ii], cont[ii], color=cmap(ii), label="z=" + str(z[ii])
    #         )
    #         ax2[ii].plot(
    #             k_ikms[ii], cont[ii], color=cmap(ii), label="z=" + str(z[ii])
    #         )

    #         yrange[0] = min(yrange[0], np.min(cont))
    #         yrange[1] = max(yrange[1], np.max(cont))

    #         if dict_data is not None:
    #             yy = (
    #                 dict_data["p1d_data"][indz]
    #                 / dict_data["p1d_model"][indz]
    #                 * cont[ii]
    #             )
    #             err_yy = (
    #                 dict_data["p1d_err"][indz]
    #                 / dict_data["p1d_model"][indz]
    #                 * cont[ii]
    #             )

    #             ax1.errorbar(
    #                 dict_data["k_ikms"][indz],
    #                 yy,
    #                 err_yy,
    #                 marker="o",
    #                 linestyle=":",
    #                 color=cmap(ii),
    #                 alpha=0.5,
    #             )
    #             ax2[ii].errorbar(
    #                 dict_data["k_ikms"][indz],
    #                 yy,
    #                 err_yy,
    #                 marker="o",
    #                 linestyle=":",
    #                 color=cmap(ii),
    #                 alpha=0.5,
    #             )

    #     ax1.axhline(1, color="k", linestyle=":")
    #     ax1.legend(ncol=4)
    #     ax1.set_ylim(yrange[0] * 0.95, yrange[1] * 1.05)
    #     ax1.set_xscale("log")
    #     ax1.set_xlabel(r"$k$ [1/Mpc]")
    #     ax1.set_ylabel(
    #         r"$P_\mathrm{1D}/P_\mathrm{1D}^\mathrm{no\," + name + "}$"
    #     )
    #     for ax in ax2:
    #         ax.axhline(1, color="k", linestyle=":")
    #         ax.legend()
    #         ax.set_ylim(yrange[0] * 0.95, yrange[1] * 1.05)
    #         ax.set_xlabel(r"$k$ [1/Mpc]")
    #         ax.set_ylabel(
    #             r"$P_\mathrm{1D}/P_\mathrm{1D}^\mathrm{no\," + name + "}$"
    #         )
    #         ax.set_xscale("log")

    #     fig1.tight_layout()
    #     fig2.tight_layout()

    #     if name is None:
    #         fig1.show()
    #         fig2.show()
    #     else:
    #         if len(z) != 1:
    #             fig1.savefig(name + "_all.pdf")
    #             fig1.savefig(name + "_all.png")
    #         fig2.savefig(name + "_z.pdf")
    #         fig2.savefig(name + "_z.png")

    def histories(self, z, like_params, null="metal"):
        """Every coefficient history of the model for one point or a batch.

        Parameters
        ----------
        z : ndarray
            Redshifts.
        like_params : mapping or None
            Scalar values (one point) or columns of shape ``(n_batch,)``.
        null : {"metal", "exp", None}, default "metal"
            Families at or below their null value (``null_vals``) are set to
            zero: ``"metal"`` compares with the null after the output
            transform for every otype; ``"exp"`` only for ``otype: exp``
            families (linear amplitudes may be negative).

        Returns
        -------
        values : dict of str to ndarray
            ``(n_batch, n_z)`` per family.
        scalar : bool
            True for one point (drop the batch axis of the results).
        """
        columns, n_batch, scalar = as_columns(like_params)
        values = {key: self.get_value_batch(key, z, columns, n_batch) for key in self.list_coeffs}
        for key in values:
            if null is None or self.null_vals is None or key not in self.null_vals:
                continue
            otype = self.prop_coeffs[key + "_otype"]
            if null == "exp" and otype != "exp":
                continue
            threshold = self.null_vals[key] if otype == "const" else np.exp(self.null_vals[key])
            values[key] = np.where(values[key] <= threshold, 0.0, values[key])
        return values, scalar
