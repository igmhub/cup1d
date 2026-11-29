r"""Finite-difference Hessian of the negative log posterior.

Used by :meth:`cup1d.inference.fitter.Fitter.estimate_mle_errors` with
``method="finite_difference"`` or ``"hybrid"`` (the default
``"gauss_newton"`` uses :mod:`cup1d.inference.curvature`). The inverse of the
Hessian gives a first error estimate without a :math:`\chi^2` scan:

1. The Hessian is computed with central differences of step ``h``, on the
   diagonal

   .. math:: H_{ii} = [f(p + h_i) + f(p - h_i) - 2 f(p)] / h^2

   and off the diagonal

   .. math:: H_{ij} = [f(p + h_i + h_j) + f(p - h_i - h_j) - f(p - h_i + h_j) - f(p + h_i - h_j)] / (4 h^2)

2. The matrix is inverted.
3. Since ``As`` and ``ns`` are sampled, the errors are propagated to
   :math:`\Delta^2_\star` and :math:`n_\star`.
"""


import numpy as np


def get_hessian(func, p0, hh=1e-4):
    """Approximate a scalar objective Hessian with central differences.

    Parameters
    ----------
    func : callable
        Scalar function accepting a one-dimensional parameter vector.
    p0 : array_like, shape (n_parameters,)
        Expansion point.
    hh : float, default: 1e-4
        Equal finite-difference step in every coordinate.

    Returns
    -------
    ndarray, shape (n_parameters, n_parameters)
        Symmetric central-difference Hessian.
    """
    def mod_elem(nelem, ind, val):
        """Return a coordinate vector with one nonzero finite-difference step."""
        xx = np.zeros(nelem)
        xx[ind] = val
        return xx

    nelem = len(p0)
    hessian = np.zeros((nelem, nelem))
    func_p0 = func(p0)
    for ii in range(nelem):
        xhh = mod_elem(nelem, ii, hh)
        hessian[ii, ii] = (
            func(p0 + xhh) + func(p0 - xhh) - 2 * func_p0
        ) / hh**2
        for jj in range(ii + 1, nelem):
            yhh = mod_elem(nelem, jj, hh)
            value = (
                func(p0 + xhh + yhh)
                + func(p0 - xhh - yhh)
                - func(p0 - xhh + yhh)
                - func(p0 + xhh - yhh)
            ) / (4 * hh**2)
            hessian[ii, jj] = value
            hessian[jj, ii] = value

    return hessian


def get_hessian_rows(func, p0, indices, hh=1e-4):
    """Approximate selected rows of a scalar objective Hessian.

    Parameters
    ----------
    func : callable
        Scalar function accepting a parameter vector.
    p0 : array_like, shape (n_parameters,)
        Expansion point.
    indices : sequence of int
        Coordinates whose Hessian rows are evaluated.
    hh : float, default: 1e-4
        Equal finite-difference step in every coordinate.

    Returns
    -------
    ndarray, shape (n_parameters, n_parameters)
        Array whose requested rows contain central-difference values and whose
        remaining rows are zero.
    """

    p0 = np.asarray(p0)
    hessian = np.zeros((len(p0), len(p0)))
    center = func(p0)
    for ii in indices:
        direction_i = np.zeros(len(p0))
        direction_i[ii] = hh
        hessian[ii, ii] = (
            func(p0 + direction_i) + func(p0 - direction_i) - 2 * center
        ) / hh**2
        for jj in range(len(p0)):
            if jj == ii:
                continue
            direction_j = np.zeros(len(p0))
            direction_j[jj] = hh
            hessian[ii, jj] = (
                func(p0 + direction_i + direction_j)
                + func(p0 - direction_i - direction_j)
                - func(p0 - direction_i + direction_j)
                - func(p0 + direction_i - direction_j)
            ) / (4 * hh**2)
    return hessian
