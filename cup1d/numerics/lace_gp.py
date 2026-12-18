"""Frozen LaCE GP P1D emulator (``lace_mpg``, CH24 bundles) as array code (NumPy or JAX).

:class:`lace.emulator.gp_emulator_multi.GPEmulator` predicts, for each
emulator input row, the 5 coefficients of a fixed sigmoid basis in
``x = k / kmax_Mpc`` (``gpolyfit``) with mean-flux experts: scikit-learn GPs
(Matern nu = 1/2 kernel) on overlapping mean-flux bins, averaged where they
overlap. The P1D is ``exp(sum_c a_c B_c(x))`` times a normalization tabulated
in (mean flux, k), linear in both.

Here the GP mean is ``K(x, X_train) alpha`` per expert (no ``normalize_y``
rescaling stored by the bundle beyond ``_y_train_mean``/``_y_train_std``, both
applied), the expert average uses the same membership rules as
``GPEmulator._predict_rows``, and on fixed wavenumber rows the basis and the k
interpolation of the normalization are precomputed matrices. A mean flux
outside the normalization table (where the LaCE ``interp1d`` raises) gives
NaN rows, rejected by the caller as an invalid P1D.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# exponents of the sigmoid basis of lace.emulator.gp_emulator_multi.func_poly
BASIS_EXPONENTS = (0.5, 1.0, 2.0, 4.0, 8.0)


@dataclass(frozen=True)
class LaceGPState:
    """Fixed arrays of the GP mean of a LaCE ``gpolyfit`` emulator."""

    input_labels: tuple
    x_mean: object
    x_std: object
    index_mF: int
    train: tuple      # per expert: X_train / length_scale, (n_train, n_in)
    train_sq: tuple   # per expert: squared norms of those rows, (n_train,)
    alpha: tuple      # per expert: (n_train, n_coeff), y rescaling folded in
    offset: tuple     # per expert: (n_coeff,)
    inv_length: tuple  # per expert: 1 / length_scale, (n_in,)
    bin_cen: object
    bin_bot: object
    bin_top: object
    t_mean: object
    t_std: object
    kmax_Mpc: float


def lace_gp_state(model, xp=np):
    """Freeze the GP mean of a LaCE ``GPEmulator`` (``gpolyfit``, Matern 1/2)."""
    from sklearn.gaussian_process.kernels import Matern

    if getattr(model, "emu_type", None) != "gpolyfit":
        raise ValueError("only LaCE gpolyfit emulators are supported")
    from lace.emulator.gp_emulator_multi import func_poly

    if model.func_poly is not func_poly:
        raise ValueError("unexpected LaCE P1D basis (BASIS_EXPONENTS follow func_poly)")
    train, train_sq, alpha, offset, inv_length = [], [], [], [], []
    for gp in model.gp:
        kernel = gp.kernel_
        if not isinstance(kernel, Matern) or float(kernel.nu) != 0.5:
            raise ValueError(f"only Matern nu = 0.5 GP kernels are supported, not {kernel}")
        inv = 1.0 / np.broadcast_to(np.asarray(kernel.length_scale, dtype=float),
                                    (gp.X_train_.shape[1],))
        scaled = np.asarray(gp.X_train_, dtype=float) * inv
        y_std = np.asarray(getattr(gp, "_y_train_std", 1.0), dtype=float)
        y_mean = np.asarray(getattr(gp, "_y_train_mean", 0.0), dtype=float)
        a = np.asarray(gp.alpha_, dtype=float)
        a = a[:, None] if a.ndim == 1 else a
        train.append(xp.asarray(scaled))
        train_sq.append(xp.asarray(np.sum(scaled ** 2, axis=1)))
        alpha.append(xp.asarray(a * y_std))
        offset.append(xp.asarray(np.broadcast_to(y_mean, (a.shape[1],)).copy()))
        inv_length.append(xp.asarray(inv))
    return LaceGPState(
        tuple(model.emu_params), xp.asarray(np.asarray(model.xscalings_mean, dtype=float)),
        xp.asarray(np.asarray(model.xscalings_std, dtype=float)), int(model.ind_mF),
        tuple(train), tuple(train_sq), tuple(alpha), tuple(offset), tuple(inv_length),
        xp.asarray(np.asarray(model.bin_mF_cen, dtype=float)),
        xp.asarray(np.asarray(model.bin_mF_bot, dtype=float)),
        xp.asarray(np.asarray(model.bin_mF_top, dtype=float)),
        xp.asarray(np.asarray(model.tscalings_mean, dtype=float)),
        xp.asarray(np.asarray(model.tscalings_std, dtype=float)), float(model.kmax_Mpc))


def evaluate_coefficients(physical, state: LaceGPState, xp=np):
    """GP coefficients ``(..., n_coeff)`` for physical inputs ``(..., n_in)``."""
    physical = xp.asarray(physical)
    shape = physical.shape[:-1]
    x = ((physical - state.x_mean) / state.x_std).reshape(-1, physical.shape[-1])
    mean_flux = x[:, state.index_mF]
    n_expert = len(state.train)
    central = xp.argmin(xp.abs(mean_flux[:, None] - state.bin_cen[None, :]), axis=1)
    total = 0.0
    count = 0.0
    for e in range(n_expert):
        member = central == e
        if e + 1 < n_expert:  # rows of the next expert below this one's top edge
            member = member | ((central == e + 1) & (mean_flux < state.bin_top[e]))
        if e > 0:  # rows of the previous expert above this one's bottom edge
            member = member | ((central == e - 1) & (mean_flux > state.bin_bot[e]))
        scaled = x * state.inv_length[e]
        # |a - b|^2 by expansion: no (rows, n_train, n_in) tensor
        sq = (xp.sum(scaled ** 2, axis=1)[:, None] + state.train_sq[e][None, :]
              - 2.0 * scaled @ state.train[e].T)
        positive = sq > 0
        distance = xp.where(positive, xp.sqrt(xp.where(positive, sq, 1.0)), 0.0)
        prediction = xp.exp(-distance) @ state.alpha[e] + state.offset[e]
        weight = xp.where(member, 1.0, 0.0)[:, None]
        total = total + weight * prediction
        count = count + weight
    coefficients = total / count * state.t_std + state.t_mean
    return coefficients.reshape(shape + (coefficients.shape[-1],))


def basis_matrix(k_iMpc, kmax_Mpc):
    """Sigmoid basis ``(..., n_k, 5)`` of ``func_poly`` at ``k / kmax``."""
    x = np.asarray(k_iMpc, dtype=float)[..., None] / kmax_Mpc
    return 1.0 / (1.0 + np.exp(np.asarray(BASIS_EXPONENTS) * x))


def normalization_tables(model, k_rows_iMpc):
    """Normalization of each fixed k row at the tabulated mean fluxes.

    Returns the mean-flux grid ``(n_mF,)`` and ``(n_z, n_k, n_mF)``: the
    LaCE table interpolated linearly in k (``np.interp``, constant beyond the
    ends) onto every row.
    """
    norm = model.input_norm
    grid = np.asarray(norm["mF"], dtype=float)
    k_table = np.asarray(norm["k_iMpc"], dtype=float)
    table = np.asarray(norm["P1D_Mpc_mF"], dtype=float)  # (n_mF, n_k_table)
    order = np.argsort(grid)
    grid, table = grid[order], table[order]
    rows = np.stack([np.stack([np.interp(k, k_table, values) for values in table], axis=-1)
                     for k in np.asarray(k_rows_iMpc, dtype=float)])
    return grid, rows


def normalization(mF, grid, tables, xp=np):
    """Normalization ``(n_batch, n_z, n_k)`` at mean fluxes ``(n_batch, n_z)``.

    Linear in the mean flux (``interp1d``); NaN outside the table.
    """
    n = grid.shape[0]
    index = xp.clip(xp.searchsorted(grid, mF) - 1, 0, n - 2)
    low, high = grid[index], grid[index + 1]
    weight = (mF - low) / (high - low)
    z_index = xp.arange(tables.shape[0])[None, :]
    # separated advanced indices come first: (n_batch, n_z, n_k)
    lower, upper = tables[z_index, :, index], tables[z_index, :, index + 1]
    value = lower * (1.0 - weight)[..., None] + upper * weight[..., None]
    inside = (mF >= grid[0]) & (mF <= grid[-1])
    return xp.where(inside[..., None], value, xp.nan)
