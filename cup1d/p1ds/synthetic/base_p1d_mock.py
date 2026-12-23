import numpy as np
from warnings import warn

from cup1d.p1ds.base_p1d_data import BaseDataP1D
from lace.emulator.smoothing_manager import apply_smoothing

# fractions of the smoothing kmax_Mpc between which the smoothed simulation P1D
# is blended into the raw one (see BaseMockP1D.set_smoothing_Mpc)
SMOOTH_BLEND = (0.7, 0.95)


def reference_layout(data_cov_label, cov_data=None, add_syst=True, p1d_fname=None):
    """Observational data set whose grids and covariance a mock copies.

    Parameters
    ----------
    data_cov_label : str
        ``Chabanier2019``, ``PD2013``, ``Karacayli2022`` or a DESI DR1 label.
    cov_data : BaseDataP1D, optional
        Already configured reference (e.g. built by
        :func:`cup1d.p1ds.factory.set_p1d` with the analysis scale cuts); it
        is returned unchanged. Without it, the reader defaults are used.
    add_syst : bool, default: True
        Include systematic errors (Chabanier2019 and PD2013 only).
    p1d_fname : str or path-like, optional
        Explicit DESI measurement file.

    Returns
    -------
    BaseDataP1D
    """
    if cov_data is not None:
        return cov_data
    from cup1d.p1ds.observations import (
        data_PD2013,
        data_Chabanier2019,
        data_Karacayli2022,
        data_DESIY1,
    )

    if data_cov_label == "Chabanier2019":
        return data_Chabanier2019.P1D_Chabanier2019(add_syst=add_syst)
    if data_cov_label == "PD2013":
        return data_PD2013.P1D_PD2013(add_syst=add_syst)
    if data_cov_label == "Karacayli2022":
        return data_Karacayli2022.P1D_Karacayli2022()
    if data_cov_label.startswith("DESIY1"):
        return data_DESIY1.P1D_DESIY1(data_label=data_cov_label, p1d_fname=p1d_fname)
    raise ValueError("Unknown data_cov_label", data_cov_label)


def reference_covariance(reference, full_zs, full_k_ikms):
    """Total and statistical covariance of the reference at the given (z, k) points.

    Each point takes the reference bin of the same redshift closest in k (the
    reference layout may hold more scales than the mock keeps).

    Returns
    -------
    tuple of ndarray
        ``(full_cov, full_cov_stat)`` in the order of ``full_zs``.
    """
    ref_zs = np.asarray(reference.full_zs)
    ref_k = np.asarray(reference.full_k_ikms)
    index = np.empty(len(full_zs), dtype=int)
    for i, (z, k) in enumerate(zip(full_zs, full_k_ikms)):
        same_z = np.flatnonzero(ref_zs == z)
        index[i] = same_z[np.argmin(np.abs(k - ref_k[same_z]))]
    grid = np.ix_(index, index)
    return (np.asarray(reference.full_cov_P1D_kms)[grid],
            np.asarray(reference.full_cov_stat_P1D_kms)[grid])


def log_cubic_spline(k_iMpc, p1d_Mpc):
    """P1D interpolator of one snapshot: cubic spline of ln P in ln k (k > 0).

    The single interpolator of every simulation mock (checked 2026-12-09 on
    MPG, Nyx and ACCEL2 by dropping every other k: the most accurate or tied,
    rms 0.09-0.15%, against up to 0.20% (max 1.4%) for ln P linear in k).
    Defined on the snapshot's k range; :func:`p1d_kms_function` extends it.
    """
    from scipy.interpolate import CubicSpline

    k, p = np.asarray(k_iMpc, dtype=float), np.asarray(p1d_Mpc, dtype=float)
    ok = (k > 0) & np.isfinite(p) & (p > 0)
    return _LogCubicSpline(CubicSpline(np.log(k[ok]), np.log(p[ok])))


# The interpolators below are classes, not closures: the mock data are pickled
# when the likelihood is broadcast to the MPI ranks of the sampler.
class _LogCubicSpline:
    def __init__(self, spline):
        self.spline = spline

    def __call__(self, x):
        return np.exp(self.spline(np.log(np.asarray(x, dtype=float))))


class _LogLinearInZ:
    def __init__(self, s0, s1, w):
        self.s0, self.s1, self.w = s0, s1, w

    def __call__(self, x):
        return np.exp((1 - self.w) * np.log(self.s0(x)) + self.w * np.log(self.s1(x)))


class _P1DkmsFunction:
    def __init__(self, p1d_Mpc, lo, lo2, hi2, hi, dkms_diMpc):
        self.p1d_Mpc, self.dkms_diMpc = p1d_Mpc, dkms_diMpc
        self.lo, self.lo2, self.hi2, self.hi = lo, lo2, hi2, hi

    def __call__(self, k_ikms):
        k_Mpc = np.asarray(k_ikms, dtype=float) * self.dkms_diMpc
        out = np.empty_like(k_Mpc)
        inside = (k_Mpc >= self.lo) & (k_Mpc <= self.hi)
        out[inside] = self.p1d_Mpc(k_Mpc[inside])
        # below the grid: local slope of the interpolator at its lowest k (the
        # chord to the second point, a factor 2 away for a box fundamental, is
        # twice as steep as the flattening P1D); above it: the last two points
        for mask, (k0, k1) in ((k_Mpc < self.lo, (self.lo, self.lo * 1.01)), (k_Mpc > self.hi, (self.hi2, self.hi))):
            if mask.any():
                p0, p1 = self.p1d_Mpc(np.array([k0, k1]))
                slope = np.log(p1 / p0) / np.log(k1 / k0)
                out[mask] = p0 * (k_Mpc[mask] / k0) ** slope
        return out * self.dkms_diMpc


def simulation_p1d_at_z(records, z, k_max_iMpc=10.0):
    """P1D interpolator (Mpc units) of simulation snapshots at redshift ``z``.

    :func:`log_cubic_spline` of each snapshot; between snapshots, ln P linear
    in z (ACCEL2, whose snapshots are not at the data redshifts). Returns the
    callable and the k grid on which it is defined.
    """
    z_sim = np.array([float(r["z"]) for r in records])
    order = np.argsort(z_sim)
    z_sim = z_sim[order]
    records = [records[i] for i in order]

    def grid(r):
        k = np.asarray(r["k_iMpc"], dtype=float)
        return k[(k > 0) & (k < k_max_iMpc)], np.asarray(r["P1D_Mpc"], dtype=float)[(k > 0) & (k < k_max_iMpc)]

    exact = np.flatnonzero(np.isclose(z_sim, z, atol=1e-4))
    if len(exact):
        k, p = grid(records[exact[0]])
        return log_cubic_spline(k, p), k
    i = int(np.clip(np.searchsorted(z_sim, z), 1, len(z_sim) - 1))
    (k0, p0), (k1, p1) = grid(records[i - 1]), grid(records[i])
    s0, s1 = log_cubic_spline(k0, p0), log_cubic_spline(k1, p1)
    w = (z - z_sim[i - 1]) / (z_sim[i] - z_sim[i - 1])
    k = k0[(k0 >= max(k0.min(), k1.min())) & (k0 <= min(k0.max(), k1.max()))]
    return _LogLinearInZ(s0, s1, w), k


def p1d_kms_function(p1d_Mpc, k_iMpc_grid, dkms_diMpc):
    """P1D [km/s] at any k [s/km] from a simulation P1D interpolator in Mpc units.

    ``p1d_Mpc`` is the interpolator a mock loader uses for the bin centres;
    beyond the simulation grid ``k_iMpc_grid`` (bin edges, and the data bins
    below the box fundamental, reach past it) the P1D is extended as a power
    law: with the interpolator's local slope at the lowest k, and through the
    two highest points at high k.
    """
    grid = np.asarray(k_iMpc_grid, dtype=float)
    grid = np.sort(grid[grid > 0])
    return _P1DkmsFunction(p1d_Mpc, grid[0], grid[1], grid[-2], grid[-1], dkms_diMpc)


def reference_bin_edges(reference, zs, k_ikms):
    """Bin edges of the reference data set for a mock's redshifts and k.

    Each mock redshift takes the nearest reference redshift and each mock
    wavenumber must be one of its bin centres (mocks keep a subset of them).

    Parameters
    ----------
    reference : BaseDataP1D
        Reference data set with ``k_ikms_min`` and ``k_ikms_max``.
    zs : array_like
        Mock redshifts.
    k_ikms : sequence of ndarray
        Mock wavenumbers per redshift, in ``s / km``.

    Returns
    -------
    tuple of list of ndarray or (None, None)
        Lower and upper edges per redshift; ``(None, None)`` when the
        reference has no edges or a wavenumber is not a reference centre
        (the edges are then inferred from the k spacing, as before).
    """
    ref_min = getattr(reference, "k_ikms_min", None)
    ref_max = getattr(reference, "k_ikms_max", None)
    if ref_min is None or ref_max is None or len(ref_min) != len(reference.z):
        return None, None
    lower, upper = [], []
    for z, k in zip(zs, k_ikms):
        iz = int(np.argmin(np.abs(np.asarray(reference.z) - z)))
        centres = np.asarray(reference.k_ikms[iz])
        index = np.array([np.argmin(np.abs(centres - kk)) for kk in np.atleast_1d(k)])
        if len(index) == 0 or not np.allclose(centres[index], k, rtol=1e-10, atol=0):
            return None, None
        lower.append(np.asarray(ref_min[iz])[index])
        upper.append(np.asarray(ref_max[iz])[index])
    return lower, upper


def raw_rows(raw, zs, k_ikms):
    """Rows of a reader's uncut layout (``raw_layout``) holding the points (z, k).

    Each point takes the nearest redshift of the measurement, as the mock loaders
    take its covariance (Nyx snapshots beyond the data redshifts borrow the last
    one until the z_max cut), and the bin of the same k.
    """
    zs, k_ikms = np.asarray(zs, dtype=float), np.asarray(k_ikms, dtype=float)
    z_raw = np.unique(raw["z"])
    rows = np.empty(len(zs), dtype=int)
    for i, (z, k) in enumerate(zip(zs, k_ikms)):
        same_z = np.flatnonzero(raw["z"] == z_raw[np.argmin(np.abs(z_raw - z))])
        j = same_z[np.argmin(np.abs(raw["k"][same_z] - k))]
        if not np.isclose(raw["k"][j], k, rtol=1e-4, atol=0):
            raise ValueError(f"k = {k} s/km at z = {z} is not a bin of the reference measurement")
        rows[i] = j
    return rows


def signal_scaled_covariance(raw, rows, p1d_kms):
    """Covariance of the reference at ``rows``, scaled to a synthetic signal ``p1d_kms``.

    The relative errors of the measurement are kept: statistical part times
    r r^T with r = (P + P_noise) / (P_data + P_noise) (its variance goes as
    (P + P_noise)^2), multiplicative systematics times (P / P_data) (P / P_data)^T,
    additive systematics unchanged. P_data is the smooth P1D of the measurement
    (its spline), so the ratio carries no data noise.

    Returns
    -------
    tuple of ndarray
        ``(cov, cov_stat)``.
    """
    p1d_kms = np.asarray(p1d_kms, dtype=float)
    p_data, p_noise = raw["P_smooth"][rows], raw["P_noise"][rows]
    r_stat = (p1d_kms + p_noise) / (p_data + p_noise)
    r_mult = p1d_kms / p_data
    grid = np.ix_(rows, rows)
    cov_stat = raw["cov_stat"][grid] * np.outer(r_stat, r_stat)
    cov = cov_stat + raw["cov_syst_mult"][grid] * np.outer(r_mult, r_mult) + raw["cov_syst_add"][grid]
    return cov, cov_stat


def split_blocks(full, sizes):
    """Diagonal blocks of a matrix ordered as consecutive groups of ``sizes``."""
    edges = np.concatenate([[0], np.cumsum(sizes)])
    return [np.array(full[a:b, a:b]) for a, b in zip(edges[:-1], edges[1:])]


EMU_COV_P1D_MODES = ("lya", "spline")
COV_SCALING_MODES = ("signal", "none")


class BaseMockP1D(BaseDataP1D):
    """Base container for mock one-dimensional power-spectrum measurements."""

    def __init__(
        self,
        zs,
        k_ikms,
        P1D_kms,
        cov_P1D_kms,
        full_zs=None,
        full_P1D_kms=None,
        full_cov_kms=None,
        full_cov_stat_kms=None,
        cov_stat=None,
        add_noise=False,
        seed=0,
        z_min=0,
        z_max=10,
        theory=None,
        k_ikms_min=None,
        k_ikms_max=None,
        P1Dsmooth_kms=None,
        reference=None,
        cov_scaling="signal",
        emu_cov_p1d="lya",
        smooth_settings=None,
    ):
        """Initialize a mock P1D measurement, optionally adding Gaussian noise.

        Parameters
        ----------
        zs : array_like of float
            Redshift-bin centers.
        k_ikms : sequence of ndarray
            Per-redshift wavenumber grids in ``s / km``.
        P1D_kms : sequence of ndarray
            Noise-free P1D measurements in ``km / s``.
        cov_P1D_kms : sequence of ndarray
            Per-redshift covariance blocks in ``(km / s)**2``.
        full_zs, full_P1D_kms, full_cov_kms, full_cov_stat_kms, cov_stat
            Optional concatenated and statistical-only data products forwarded
            to :class:`BaseDataP1D`.
        add_noise : bool, default: False
            Draw one Gaussian realization of the full covariance (all redshifts
            together) when it is given, else one per redshift bin.
        seed : int, default: 0
            Seed used for the independent per-redshift random draws.
        z_min, z_max : float, default: 0, 10
            Inclusive redshift range retained by the base container.
        theory : object, optional
            Theory object used to store the cosmological and IGM truth values.
        k_ikms_min, k_ikms_max : sequence of ndarray, optional
            Bin edges in ``s / km`` (e.g. of the reference data set); inferred
            from the k spacing when omitted.
        P1Dsmooth_kms : sequence of ndarray, optional
            P1D that scales the relative emulator covariance. Default: the
            Lyman-alpha-only P1D of the mock (no contaminants, resolution or
            noise), averaged over the bins, that :meth:`observed_binned`
            keeps; ``None`` when it was not built (the likelihood then scales
            by the mock P1D itself). Used with ``emu_cov_p1d="lya"``.
        reference : BaseDataP1D, optional
            Reference measurement whose layout the synthetic data copy. Its
            ``raw_layout`` (whole measurement before cuts: DESI DR1, HIRES)
            enables the two options below.
        cov_scaling : {"signal", "none"}, default: "signal"
            ``"signal"``: the covariance keeps the relative errors of the
            measurement (:func:`signal_scaled_covariance`), so a synthetic P1D
            above or below the data gets proportionally larger or smaller errors
            (YAML ``mock_cov_scaling``).
        emu_cov_p1d : {"lya", "spline"}, default: "lya"
            P1D that scales the relative emulator covariance (YAML
            ``emu_cov_p1d``): the Lyman-alpha-only P1D, or the spline of the
            synthetic P1D, contaminated and noisy, over the whole measurement
            range as for the data (synthetic P1D and noise also outside the kept
            scales, the noise there drawn conditionally on the kept one, so the
            kept data are the same in both modes).
        smooth_settings : mapping, optional
            Spline settings (YAML ``smooth_p1d``).
        """
        if cov_scaling not in COV_SCALING_MODES:
            raise ValueError(f"mock_cov_scaling must be one of {COV_SCALING_MODES}, not {cov_scaling!r}")
        if emu_cov_p1d not in EMU_COV_P1D_MODES:
            raise ValueError(f"emu_cov_p1d must be one of {EMU_COV_P1D_MODES}, not {emu_cov_p1d!r}")
        lya_kms = getattr(self, "_lya_binned_kms", None)
        self.__dict__.pop("_lya_binned_kms", None)
        if P1Dsmooth_kms is None and emu_cov_p1d == "lya":
            P1Dsmooth_kms = lya_kms
        sizes = [len(p) for p in P1D_kms]
        raw = getattr(reference, "raw_layout", None)
        rows = None
        if raw is not None and full_P1D_kms is not None:
            rows = raw_rows(raw, np.repeat(np.asarray(zs, dtype=float), sizes), np.concatenate(k_ikms))
        if cov_scaling == "signal":
            if rows is None:
                from cup1d.utils.warn_once import warn_once
                warn_once("synthetic data without the reference's uncut layout: covariance not "
                          "scaled to the synthetic signal", key="mock-cov-scaling")
            else:
                full_cov_kms, full_cov_stat_kms = signal_scaled_covariance(raw, rows, full_P1D_kms)
                cov_P1D_kms = split_blocks(full_cov_kms, sizes)
                cov_stat = split_blocks(full_cov_stat_kms, sizes)
        noiseless_full = None if full_P1D_kms is None else np.array(full_P1D_kms, dtype=float)

        if add_noise:
            warn("Perturbing data by adding Gaussian noise")
            if full_P1D_kms is not None and full_cov_kms is not None:
                # one realization of the full covariance (correlated across
                # redshifts, as the data), in the full vector the likelihood
                # uses and in the per-redshift blocks alike
                full_P1D_kms, Pk_perturb_kms = self.get_full_perturbed(
                    P1D_kms, full_P1D_kms, full_cov_kms, seed=seed)
            else:
                Pk_perturb_kms = self.get_Pk_iz_perturbed(P1D_kms, cov_P1D_kms, seed=seed)
        else:
            Pk_perturb_kms = P1D_kms
        if emu_cov_p1d == "spline":
            P1Dsmooth_kms = self._spline_scale(theory, zs, k_ikms, raw, rows, noiseless_full,
                                               Pk_perturb_kms, cov_P1D_kms, cov_scaling,
                                               add_noise, seed, smooth_settings)
        if theory is not None:
            # truth at the redshifts kept below (Likelihood.set_truth aligns
            # the truth and fiducial IGM by these redshifts)
            truth_zs = np.asarray(zs)
            self.set_truth(theory, truth_zs[(truth_zs >= z_min) & (truth_zs <= z_max)])

        super().__init__(
            zs,
            k_ikms,
            Pk_perturb_kms,
            cov_P1D_kms,
            z_min=z_min,
            z_max=z_max,
            full_zs=full_zs,
            full_P1D_kms=full_P1D_kms,
            full_cov_kms=full_cov_kms,
            full_cov_stat_kms=full_cov_stat_kms,
            cov_stat=cov_stat,
            k_ikms_min=k_ikms_min,
            k_ikms_max=k_ikms_max,
            P1Dsmooth_kms=P1Dsmooth_kms,
        )

    def _spline_scale(self, theory, zs, k_ikms, raw, rows, noiseless_full, noisy_kms, cov_P1D_kms,
                      cov_scaling, add_noise, seed, smooth_settings):
        """Spline of the noisy synthetic P1D over the whole reference measurement, at the kept points."""
        from cup1d.p1ds.smooth_p1d import smooth_lists, smooth_rows_settings
        from cup1d.utils.warn_once import warn_once

        sizes = [len(k) for k in k_ikms]
        if rows is None:
            warn_once("emu_cov_p1d: spline without the reference's uncut layout: spline of the "
                      "kept scales only", key="emu-cov-spline-kept")
            return smooth_lists(zs, k_ikms, noisy_kms, [np.diag(c) for c in cov_P1D_kms],
                                settings=smooth_settings)
        z_lo, z_hi = self._synthetic_z_range()
        # kept points at their measurement redshift (Nyx snapshots beyond the data
        # redshifts borrow the last one: they take its spline and are cut by z_max)
        z_kept = np.repeat(np.asarray(zs, dtype=float), sizes)
        matched = np.flatnonzero(np.isclose(z_kept, raw["z"][rows], atol=1e-4))
        kept = np.zeros(len(raw["z"]), dtype=bool)
        kept[rows] = True
        extra = np.flatnonzero(raw["usable"] & ~kept & (raw["z"] >= z_lo - 1e-4) & (raw["z"] <= z_hi + 1e-4))
        p_extra = self._observed_on_rows(theory, raw["z"][extra], raw["k_min"][extra], raw["k_max"][extra])
        # back to the state of the kept redshifts
        theory.model_igm.set_fid_igm(np.asarray(zs))
        theory.set_fid_cosmo(np.asarray(zs))
        all_rows = np.concatenate([rows[matched], extra])
        p_all = np.concatenate([noiseless_full[matched], p_extra])
        if cov_scaling == "signal":
            cov_all = signal_scaled_covariance(raw, all_rows, p_all)[0]
        else:
            cov_all = raw["cov"][np.ix_(all_rows, all_rows)]
        n_k = len(matched)
        noisy_all = p_all.copy()
        noisy_all[:n_k] = np.concatenate(noisy_kms)[matched]
        if add_noise and len(extra):
            # the extra points conditioned on the noise of the kept ones
            c_kk, c_ek, c_ee = cov_all[:n_k, :n_k], cov_all[n_k:, :n_k], cov_all[n_k:, n_k:]
            gain = np.linalg.solve(c_kk, c_ek.T).T
            cond = c_ee - gain @ c_ek.T
            # conditional covariance: symmetric, round-off negative eigenvalues set to zero
            values, vectors = np.linalg.eigh(0.5 * (cond + cond.T))
            root = vectors * np.sqrt(np.clip(values, 0, None))
            rng = np.random.default_rng([int(seed), 1])
            noisy_all[n_k:] += gain @ (noisy_all[:n_k] - p_all[:n_k]) + root @ rng.standard_normal(len(extra))
        z_all, k_all = raw["z"][all_rows], raw["k"][all_rows]
        order = np.lexsort((k_all, z_all))
        smooth = np.empty(len(all_rows))
        smooth[order] = smooth_rows_settings(z_all[order], k_all[order], noisy_all[order],
                                             np.diag(cov_all)[order], smooth_settings)
        # kept for checks and figures (arrays only)
        self.spline_rows = dict(z=z_all, k=k_all, P=noisy_all, P_noiseless=p_all, P_smooth=smooth,
                                var=np.diag(cov_all), kept=np.arange(len(all_rows)) < n_k)
        smooth_kept = np.empty(len(rows))
        position = {row: i for i, row in enumerate(all_rows[:n_k])}
        for i, row in enumerate(rows):
            smooth_kept[i] = smooth[position[row]] if row in position else np.nan
        if np.isnan(smooth_kept).any():
            raise ValueError("kept points without a measurement row in the spline")
        return np.split(smooth_kept, np.cumsum(sizes)[:-1])

    def _synthetic_z_range(self):
        """Redshifts at which :meth:`_observed_on_rows` can build the synthetic P1D (snapshots)."""
        z_sim = [float(r["z"]) for r in (getattr(self, "testing_data", None) or [])]
        if not z_sim:
            return np.inf, -np.inf
        return min(z_sim), max(z_sim)

    def _observed_on_rows(self, theory, z_rows, k_min_rows, k_max_rows, n_fine=32):
        """Synthetic observed P1D averaged over arbitrary bins (simulation mocks).

        Smoothed simulation P1D (``self.testing_data``) interpolated to each
        redshift, two-fluid corrected, times the true observation model, on
        ``n_fine`` points per bin, as :meth:`observed_binned`.
        """
        from cup1d.models.observation import apply_observation_model

        out = np.empty(len(z_rows))
        u = (np.arange(n_fine) + 0.5) / n_fine
        for z in np.unique(z_rows):
            sel = np.flatnonzero(z_rows == z)
            zarr = np.array([z])
            dkms = np.atleast_1d(theory.fid_cosmo["cosmo"].get_dkms_dMpc(zarr))
            sim_p1d, sim_k = simulation_p1d_at_z(self.testing_data, z)
            p1d = p1d_kms_function(sim_p1d, sim_k, dkms[0])
            k_lo, k_hi = k_min_rows[sel], k_max_rows[sel]
            kf = (k_lo[:, None] + u[None, :] * (k_hi - k_lo)[:, None]).ravel()
            pf = self._two_fluid(z, kf, p1d(kf))
            mF = self.simulation_mean_flux(zarr, theory.model_igm.models["F_model"].get_mean_flux(zarr))
            obs = apply_observation_model(theory.model_cont, theory.model_syst, zarr, [kf], [pf], mF, dkms)[0][0]
            out[sel] = np.asarray(obs).reshape(len(sel), n_fine).mean(axis=1)
        return out

    def _two_fluid(self, z, k, p):
        """Simulation P1D corrected from single- to two-fluid initial conditions (``self.single_fluid_ic``)."""
        from cup1d.p1ds.synthetic.single_fluid_ic import single_fluid_ic_ratio

        form = getattr(self, "single_fluid_ic", None)
        if not form:
            return p
        return np.asarray(p, dtype=float) / single_fluid_ic_ratio(k, z, form)

    @staticmethod
    def get_full_perturbed(P1D_kms, full_P1D_kms, full_cov_kms, seed=0):
        """One Gaussian realization of the full covariance added to the full P1D vector.

        Returns the perturbed full vector and its split into the per-redshift
        rows of ``P1D_kms`` (the full vector concatenates them in order).
        """
        sizes = [len(p) for p in P1D_kms]
        full = np.asarray(full_P1D_kms, dtype=float)
        if sum(sizes) != len(full) or not np.allclose(np.concatenate(P1D_kms), full, rtol=1e-12, atol=0):
            raise ValueError("the full P1D vector does not concatenate the per-redshift P1D")
        rng = np.random.default_rng(seed)
        noisy = full + rng.multivariate_normal(np.zeros(len(full)), np.asarray(full_cov_kms, dtype=float))
        return noisy, np.split(noisy, np.cumsum(sizes)[:-1])

    def get_Pk_iz_perturbed(self, P1D_kms, cov_P1D_kms, nsamples=1, seed=0):
        """Draw correlated Gaussian P1D realizations independently by redshift.

        Parameters
        ----------
        P1D_kms : sequence of ndarray
            Mean P1D vectors in ``km / s``.
        cov_P1D_kms : sequence of ndarray
            Matching covariance blocks with shape ``(nk, nk)`` in
            ``(km / s)**2``.
        nsamples : int, default: 1
            Number of draws in every redshift bin.
        seed : int, default: 0
            Seed for NumPy's random generator.

        Returns
        -------
        list of ndarray
            One vector of shape ``(nk,)`` per redshift when ``nsamples == 1``;
            otherwise arrays of shape ``(nsamples, nk)``.  Cross-redshift
            covariance is not sampled.
        """

        rng = np.random.default_rng(seed)
        Pk_iz_perturb = []

        for iz in range(len(P1D_kms)):
            _ = rng.multivariate_normal(P1D_kms[iz], cov_P1D_kms[iz], nsamples)
            if nsamples == 1:
                Pk_iz_perturb.append(_[0])
            else:
                Pk_iz_perturb.append(_)

        return Pk_iz_perturb

    def observed_binned(self, theory, zs, k_ikms, P1D_kms, k_ikms_min, k_ikms_max, mean_flux,
                        dkms_diMpc, n_fine=32):
        """Mock P1D as the likelihood builds its model: fine grid, then bin average.

        Within each data bin, the simulation P1D is evaluated at ``n_fine``
        points (the interpolator of the loader, ``self._p1d_functions``),
        multiplied by the observation model of the true theory (contaminants,
        resolution), and averaged uniformly in k, as
        :class:`cup1d.utils.rebinning.Rebinning` averages the model (its
        ``k_rebin_factor`` is 32 by default). Contaminants oscillate within a
        bin (SiIII: period ~0.003 s/km, against bins of 0.0005 (DESI) and
        0.002-0.01 s/km (hires)), and the P1D curves over the wide hires bins.
        Without bin edges: the model at the bin centres. With
        ``self.single_fluid_ic`` set to a form of :func:`single_fluid_ic_ratio`,
        the simulation P1D is first divided by it (Nyx and ACCEL2 simulations to
        two-fluid initial conditions, as the emulator's training set).

        Also keeps the same simulation P1D averaged over the bins without the
        observation model (``self._lya_binned_kms``): the Lyman-alpha-only P1D
        that scales the emulator covariance (:class:`BaseMockP1D`).
        """
        from cup1d.models.observation import apply_observation_model
        from cup1d.p1ds.synthetic.single_fluid_ic import single_fluid_ic_ratio

        def two_fluid(z, k, p):
            form = getattr(self, "single_fluid_ic", None)
            if not form:
                return p
            return np.asarray(p, dtype=float) / single_fluid_ic_ratio(k, z, form)

        functions = getattr(self, "_p1d_functions", None) or []
        if k_ikms_min is None or k_ikms_max is None or len(functions) != len(zs):
            if k_ikms_min is not None:
                print("mock: no simulation P1D interpolator per redshift; model at the bin centres")
            P1D_kms = [two_fluid(z, k, p) for z, k, p in zip(zs, k_ikms, P1D_kms)]
            self._lya_binned_kms = [np.asarray(p, dtype=float) for p in P1D_kms]
            return apply_observation_model(theory.model_cont, theory.model_syst, zs, k_ikms,
                                           P1D_kms, mean_flux, dkms_diMpc)[0]
        u = (np.arange(n_fine) + 0.5) / n_fine
        fine_k, fine_p, sizes = [], [], []
        for iz in range(len(zs)):
            k_min, k_max = np.asarray(k_ikms_min[iz], float), np.asarray(k_ikms_max[iz], float)
            kf = (k_min[:, None] + u[None, :] * (k_max - k_min)[:, None]).ravel()
            fine_k.append(kf)
            fine_p.append(two_fluid(zs[iz], kf, functions[iz](kf)))
            sizes.append(len(k_min))
        observed = apply_observation_model(theory.model_cont, theory.model_syst, zs, fine_k,
                                           fine_p, mean_flux, dkms_diMpc)[0]
        # only needed to build the mock: not kept, so that the data sent to the
        # MPI ranks (pickled by Analysis) are the arrays alone
        del self._p1d_functions
        self._lya_binned_kms = [np.asarray(fine_p[iz], dtype=float).reshape(n_k, n_fine).mean(axis=1)
                                for iz, n_k in enumerate(sizes)]
        return [np.asarray(observed[iz]).reshape(n_k, n_fine).mean(axis=1)
                for iz, n_k in enumerate(sizes)]

    def simulation_mean_flux(self, zs, fallback):
        """Mean flux of the simulation at ``zs``, for the contaminant terms.

        The multiplicative metal terms scale with ``1 / (1 - mF)``; a mock
        contaminated with another history's mean flux (the ``true_igm`` labels,
        mpg_central for Nyx and ACCEL2) is not the model of the fit at the
        simulation truth. Interpolates (linearly in z) the ``mF`` of
        ``self.testing_data``; ``fallback`` (the true theory) wherever the
        snapshots do not cover ``zs`` or have no finite ``mF``.
        """
        records = [(float(r["z"]), float(r["mF"])) for r in (getattr(self, "testing_data", None) or [])
                   if "mF" in r and np.isfinite(r["mF"]) and r["mF"] > 0]
        fallback = np.asarray(fallback, dtype=float)
        if len(records) < 2:
            print("mock contaminants: no simulation mean flux, using the true IGM's")
            return fallback
        z_sim, f_sim = np.array(sorted(records)).T
        zs = np.asarray(zs, dtype=float)
        covered = (zs >= z_sim[0] - 1e-3) & (zs <= z_sim[-1] + 1e-3)
        out = np.where(covered, np.interp(zs, z_sim, f_sim), fallback)
        if not covered.all():
            print(f"mock contaminants: true IGM mean flux at z = {zs[~covered]} (outside the snapshots)")
        return out

    def set_smoothing_Mpc(self, emulator, list_data_Mpc, fprint=print):
        """Smooth externally supplied P1D arrays expressed in comoving units.

        Parameters
        ----------
        emulator : object
            Emulator defining the smoothing calibration.
        list_data_Mpc : list of dict
            One dictionary per redshift containing ``k_iMpc`` in ``1 / Mpc``
            and ``P1D_Mpc`` in ``Mpc``.
        fprint : callable, default: print
            Status-reporting callback forwarded to the smoothing helper.

        Returns
        -------
        list of dict
            Input dictionaries, with ``P1D_Mpc`` replaced by
            ``P1D_Mpc_smooth`` where the helper provided a smoothed result.
        """

        apply_smoothing(emulator, list_data_Mpc, fprint=fprint)
        # The smoothing is calibrated up to emulator.kmax_Mpc (4.25/Mpc for
        # CH24_mpgcen_gpr) and extrapolates badly above it (10-30% at
        # 4-7/Mpc, the high-resolution range), while the simulation P1D is
        # already smooth there (< 0.5% scatter at 2-4/Mpc): keep the smoothed
        # P1D below SMOOTH_BLEND[0] * kmax, the raw one above
        # SMOOTH_BLEND[1] * kmax, and blend linearly in between.
        kmax = getattr(emulator, "kmax_Mpc", None)
        for ii in range(len(list_data_Mpc)):
            entry = list_data_Mpc[ii]
            if "P1D_Mpc_smooth" not in entry:
                continue
            smooth = np.asarray(entry["P1D_Mpc_smooth"], dtype=float)
            if kmax is not None:
                k = np.asarray(entry["k_iMpc"], dtype=float)
                lo, hi = SMOOTH_BLEND[0] * kmax, SMOOTH_BLEND[1] * kmax
                w = np.clip((k - lo) / (hi - lo), 0.0, 1.0)
                smooth = (1 - w) * smooth + w * np.asarray(entry["P1D_Mpc"], dtype=float)
            entry["P1D_Mpc"] = smooth

        return list_data_Mpc

    def set_truth(self, theory, zs):
        """Record cosmological, linear-power, and IGM truth values.

        Parameters
        ----------
        theory : object
            Cup1D theory object with initialized fiducial cosmology and IGM
            models.
        zs : array_like of float
            Redshifts at which to evaluate the IGM history.

        Notes
        -----
        The method replaces :attr:`truth` with ``cosmo``, ``linP``, and ``igm``
        mappings.  Thermal velocity and pressure scales are recorded in
        ``km / s`` and ``s / km``, respectively.
        """
        # setup fiducial cosmology
        self.truth = {}

        sim_cosmo = theory.fid_cosmo["cosmo"]
        background = sim_cosmo.get_background_params()
        primordial = sim_cosmo.get_primordial_params()

        self.truth["cosmo"] = {
            "ombh2": background["ombh2"],
            "omch2": background["omch2"],
            "As": primordial["As"],
            "ns": primordial["ns"],
            "nrun": primordial["nrun"],
            "H0": sim_cosmo.get_H0(),
            "mnu": sim_cosmo.get_mnu(),
        }

        self.truth["linP"] = {}
        cosmo_params = ["Delta2_star", "n_star", "alpha_star"]
        for par in cosmo_params:
            self.truth["linP"][par] = theory.fid_cosmo["linP_params"][par]

        truth_z = np.asarray(zs)
        self.truth["igm"] = {
            "z": truth_z,
            "tau_eff": theory.model_igm.models["F_model"].get_tau_eff(
                truth_z
            ),
            "gamma": theory.model_igm.models["T_model"].get_gamma(truth_z),
            "sigT_kms": theory.model_igm.models["T_model"].get_sigT_kms(
                truth_z
            ),
            "kF_kms": theory.model_igm.models["P_model"].get_kF_kms(truth_z),
        }
        # filtering scale of emulators that take it (forest_mpg7, forest_mpg7a): the input the true theory gave
        # the emulator (a sampled history, else the integral of the sigT history)
        if "kF_filt_Mpc" in getattr(theory.emulator, "emu_params", ()) and len(truth_z):
            emu_call, dkms = theory.get_emulator_calls(truth_z)
            self.truth["igm"]["kF_filt_kms"] = np.asarray(emu_call["kF_filt_Mpc"], dtype=float) / np.asarray(dkms)

        if "u0_eV_per_mp" in theory.model_igm.models["P_model"].list_coeffs:
            self.truth["igm"]["u0_eV_per_mp"] = theory.model_igm.models["P_model"].get_u0(truth_z)

    # def _get_cosmo(self, nyx_version="Jul2024"):
    #     # get cosmology
    #     fname = get_nyx_path() / ("nyx_emu_cosmo_" + nyx_version + ".npy")
    #     data_cosmo = np.load(fname, allow_pickle=True)

    #     true_cosmo = None
    #     for ii in range(len(data_cosmo)):
    #         if data_cosmo[ii]["sim_label"] == self.input_sim:
    #             true_cosmo = camb_cosmo.get_Nyx_cosmology(
    #                 data_cosmo[ii]["cosmo_params"]
    #             )
    #             break
    #     if true_cosmo is None:
    #         raise ValueError(f"Cosmo not found in {fname} for {self.input_sim}")

    #     return true_cosmo

    # def _get_igm(self):
    #     """Load IGM history"""
    #     fname = get_nyx_path() / "IGM_histories.npy"
    #     igm_hist = np.load(fname, allow_pickle=True).item()
    #     if self.input_sim not in igm_hist:
    #         raise ValueError(
    #             self.input_sim
    #             + " not found in "
    #             + fname
    #             + r"\n Check out the LaCE script save_"
    #             + self.input_sim[:3]
    #             + "_IGM.py"
    #         )
    #     else:
    #         true_igm = igm_hist[self.input_sim]

    #     return true_igm
