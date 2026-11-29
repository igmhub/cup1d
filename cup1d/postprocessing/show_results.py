import numpy as np

from scipy.stats import chi2 as chi2_scipy


def print_results(like, out_chi2, out_mle_cube):
    """Print goodness-of-fit statistics for independent redshift-bin fits.

    Parameters
    ----------
    like : cup1d.likelihood.likelihood.Likelihood
        Likelihood containing exactly one P1D data set.
    out_chi2 : sequence of float
        Best-fit chi-squared values, ordered by P1D redshift bin.
    out_mle_cube : sequence of array_like
        Best-fit sampling cubes aligned with ``out_chi2``. Their lengths set
        the number of fitted degrees of freedom per bin.

    Raises
    ------
    ValueError
        If the likelihood contains multiple P1D data sets or more fit results
        than redshift bins.
    """

    if len(like.data) != 1:
        raise ValueError("print_results requires exactly one P1D data set")
    data = next(iter(like.data.values()))
    if len(out_chi2) > len(data.z):
        raise ValueError("More fit results than available P1D redshift bins")

    ndeg_all = 0
    props = []
    chi2_all = 0
    print(r"$z$ & $\chi^2$ & ndeg & prob\\ \hline")
    for ii in range(len(out_chi2)):
        ndeg = len(data.k_ikms[ii]) - len(out_mle_cube[ii])
        prob = chi2_scipy.sf(out_chi2[ii], ndeg)
        print(
            data.z[ii],
            "&",
            np.round(out_chi2[ii], 2),
            "&",
            ndeg,
            "&",
            np.round(prob * 100, 2),
            "\\\\",
        )
        ndeg_all += ndeg
        chi2_all += out_chi2[ii]
        props.append(prob)

    prob = chi2_scipy.sf(chi2_all, ndeg_all)
    print(r"\hline")
    print(
        "All",
        "&",
        np.round(chi2_all, 2),
        "&",
        ndeg_all,
        "&",
        np.round(prob * 100, 2),
        "\\\\",
        r"\hline",
    )
    print("Prob", prob * 100)
