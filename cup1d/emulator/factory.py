"""cup1d's single interface to the P1D emulators.

LaCE's Gaussian process predicts the P1D directly
(``emulate_p1d_Mpc(inputs, k)``); ForestFlow predicts Arinyo coefficients that
are projected to P1D with the linear power of a cosmology
(``emulate_p1d_Mpc(zs, k, inputs, cosmologies=...)``). :class:`Emulator`
gives both one batched interface, used by the native theory
(:class:`cup1d.theory.theory.Theory`) and by the Cobaya theory of
lya_interface, so that both evaluate the same emulator in the same way.
"""

import copy

import numpy as np

# cup1d labels of the LaCE central GP bundles
_LACE_ALIASES = {
    "lace_mpg": "CH24_mpgcen_gpr",
    "lace_nyx": "CH24_nyxcen_gpr",
}
# ForestFlow Gaussian process (the cINN is kept in ForestFlow only for its
# 2025 figures)
# arinyo_direct: the Arinyo model with fitted coefficients, no GP
# (cup1d.emulator.arinyo_direct); projected to P1D as forest_mpg_gp
# forest_mpg7: seven inputs (+ kF_filt_Mpc, the filtering scale from the sigT history)
# forest_mpg7a: forest_mpg7 trained with each simulation's own z_rei; kF_filt sampled (igm_params kF_filt_kms)
# forest_mpg7b: forest_mpg7 inputs, linear mean + residual GP blended out beyond the training rows
FORESTFLOW_LABELS = ("forest_mpg_gp", "forest_mpg7", "forest_mpg7a", "forest_mpg7b", "arinyo_direct")
_REMOVED_LABELS = ("forest_mpg", "forest_mpg_fix", "forest_mpg_old", "forest_mpg_cinn")


def is_forestflow_label(label):
    """ForestFlow emulator labels: FORESTFLOW_LABELS and trial variants of the seven-input GP (``forest_mpg7*``,
    e.g. forest_mpg7_opt: ForestFlow loads any ``data/gp_emulators/forest_mpg7*.npz``)."""
    return label in FORESTFLOW_LABELS or str(label).startswith("forest_mpg7")
# lowest snapshot of the MPG and Nyx training suites, the lower redshift
# limit of emulators whose bundle does not store one
TRAINING_ZMIN = 2.0


class Emulator:
    """One P1D emulator (LaCE GP or ForestFlow) behind one batched interface.

    Parameters
    ----------
    label : str, default="lace_mpg"
        ``lace_mpg``/``lace_nyx`` (LaCE central GP bundles; other LaCE labels
        are passed to :func:`lace.emulator.emulator_manager.set_emulator`),
        or ``forest_mpg_gp`` (ForestFlow Gaussian process).
    model : object, optional
        An already built LaCE or ForestFlow emulator (tests, custom bundles);
        ``label`` then only names it.
    projection : mapping, optional
        P3D-to-P1D quadrature of ForestFlow (YAML ``projection``), built by
        :func:`cup1d.theory.projection.make_integrator`; None or an empty
        mapping gives ForestFlow's default ``P1DIntegratorKMu()``. Ignored
        by LaCE, which predicts the P1D directly.
    **options
        Passed to ForestFlow's :class:`forestflow.emulator.P1DEmulator`.

    Attributes
    ----------
    label : str
        The cup1d label.
    model : object
        The LaCE ``GPEmulator`` or ForestFlow ``P1DEmulator``. Attributes not
        defined here are read from it (e.g. ``input_norm`` of LaCE).
    forestflow : bool
        True for ForestFlow (Arinyo coefficients projected to P1D).
    integrator : P1DIntegratorKMu or P1DIntegrator or None
        Projection quadrature of ForestFlow (None for LaCE).
    """

    def __init__(self, label="lace_mpg", model=None, projection=None, **options):
        if label in _REMOVED_LABELS:
            raise ValueError(
                f"emulator_label {label!r} is not supported by cup1d: use 'forest_mpg_gp' "
                "(ForestFlow Gaussian process) or 'lace_mpg'"
            )
        self.label = label
        # ForestFlow: Arinyo coefficients projected to P1D (also for a given model)
        self.forestflow = is_forestflow_label(label) or (
            model is not None and hasattr(model, "evaluate_arinyo"))
        if model is not None:
            self.model = model
        elif label == "arinyo_direct":
            if options:
                raise ValueError(f"options {sorted(options)} do not apply to arinyo_direct")
            from cup1d.emulator.arinyo_direct import arinyo_direct_model

            self.model = arinyo_direct_model()
        elif self.forestflow:
            from forestflow.emulator import P1DEmulator

            self.model = P1DEmulator(name_emu=label, **options)
        else:
            if options:
                raise ValueError(f"options {sorted(options)} apply only to ForestFlow emulators")
            from lace.emulator import emulator_manager

            self.model = emulator_manager.set_emulator(
                emulator_label=_LACE_ALIASES.get(label, label)
            )
        self.integrator = None
        if self.forestflow:
            from cup1d.theory.projection import make_integrator

            self.integrator = make_integrator(projection)

    def __getattr__(self, name):
        # only called for attributes not found on the interface itself
        if name == "model":
            raise AttributeError(name)
        return getattr(self.model, name)

    def __repr__(self):
        return f"Emulator({self.label!r})"

    # ------------------------------------------------------------------ inputs
    @property
    def emu_params(self):
        """Names of the emulator inputs."""
        return list(self.model.emu_params)

    @property
    def kp_Mpc(self):
        """Pivot of the linear-power inputs in 1/Mpc."""
        return self.model.kp_Mpc

    @property
    def emulator_label(self):
        """Label of the underlying bundle (names its covariance file)."""
        return self.model.emulator_label

    @property
    def zmin(self):
        """Lowest redshift of the emulator domain.

        The bundle's own ``zmin``/``z_min`` if it stores one, else
        :data:`TRAINING_ZMIN` (lowest training snapshot).
        """
        for name in ("zmin", "z_min"):
            value = getattr(self.model, name, None)
            if value is not None:
                return float(value)
        return TRAINING_ZMIN

    @property
    def zmax(self):
        """Highest redshift of the emulator domain, or None if unknown.

        ForestFlow: ``zmax`` of the bundle metadata (4.6 for
        ``forest_mpg_gp``); LaCE: the training redshift cut ``z_max`` of the
        GP (5.5 for the CH24 bundles).
        """
        for name in ("zmax", "z_max"):
            try:
                value = getattr(self.model, name)
            except AttributeError:
                continue
            if value is not None:
                return float(value)
        return None

    def check_redshifts(self, zs):
        """Raise if redshifts are outside the emulator domain.

        Parameters
        ----------
        zs : array_like
            Redshifts of the data (or of a requested prediction).

        Raises
        ------
        ValueError
            If any redshift is below :attr:`zmin` or above :attr:`zmax`.
        """
        zs = np.atleast_1d(np.asarray(zs, dtype=float))
        if zs.size == 0:
            return
        zmax = self.zmax
        if zs.min() < self.zmin - 1e-8 or (zmax is not None and zs.max() > zmax + 1e-8):
            raise ValueError(
                f"redshifts {zs.min():g}-{zs.max():g} outside the domain of "
                f"emulator {self.label} ({self.zmin:g} <= z <= {zmax}); "
                "restrict z_min/z_max"
            )

    @property
    def kmax_iMpc(self):
        """Largest parallel wavenumber (1/Mpc) of the training, or None if unknown.

        ForestFlow: the P1D fitting cut of the bundle (``kmax_1d_iMpc``, 6.0
        for ``forest_mpg_gp``); LaCE: the k range of the GP (``kmax_Mpc``,
        4.25 for the CH24 bundles).
        """
        for name in ("kmax_1d_iMpc", "kmax_Mpc") if self.forestflow else ("kmax_Mpc",):
            value = getattr(self.model, name, None)
            if value is not None:
                return float(value)
        return None

    @property
    def kmin_iMpc(self):
        """Smallest parallel wavenumber (1/Mpc) of the training, or None if unknown.

        LaCE: ``kmin_Mpc`` of the GP (0.02 for the CH24 bundles). ForestFlow
        bundles store no lower limit (``kmin_1d_iMpc`` if a bundle has one):
        their P1D is the projection of a P3D model built on the linear power.
        """
        for name in ("kmin_1d_iMpc",) if self.forestflow else ("kmin_Mpc",):
            value = getattr(self.model, name, None)
            if value is not None:
                return float(value)
        return None

    @property
    def suite(self):
        """Training simulation suite (``"mpg"`` or ``"nyx"``)."""
        return self.model.list_sim_cube[0][:3]

    @property
    def batches(self):
        """Whether batches of points are cheaper per point than single points.

        True for the LaCE GP (one call for all rows); ForestFlow evaluates
        one linear power per cosmology, so batching does not pay.
        """
        return not self.forestflow

    # ------------------------------------------------------------- predictions
    def set_cosmology(self, cosmology):
        """Fiducial cosmology of ForestFlow's linear power (no-op for LaCE)."""
        if self.forestflow:
            self.model.set_cosmology(cosmology)

    def independent_copy(self):
        """A copy whose cosmology can be set without changing this one.

        The trained model is shared (read only).
        """
        new = copy.copy(self)
        new.model = copy.copy(self.model)
        return new

    def arinyo(self, inputs):
        """Arinyo coefficients of ForestFlow for inputs of any shape.

        Parameters
        ----------
        inputs : mapping
            Emulator inputs, all of one shape (scalar, ``(n_z,)`` or
            ``(n_batch, n_z)``).

        Returns
        -------
        dict
            Coefficients with the shape of the inputs (deterministic for the
            GP), the same for native cup1d and the Cobaya theory.

        Raises
        ------
        ValueError
            For an emulator that predicts the P1D directly (LaCE).
        """
        if not self.forestflow:
            raise ValueError(f"{self.label} predicts the P1D directly: no Arinyo coefficients")
        return self.model.evaluate_arinyo(inputs)

    def p1d_Mpc(self, zs, k_iMpc, inputs, cosmologies=None):
        """P1D in Mpc for a batch of points.

        Parameters
        ----------
        zs : array_like
            Redshifts.
        k_iMpc : ndarray, shape (n_batch, n_z, n_k)
            Parallel wavenumbers in 1/Mpc (zero padded rows allowed).
        inputs : mapping
            Emulator inputs of shape ``(n_batch, n_z)``.
        cosmologies : sequence, optional
            One LaCE cosmology per row; required by ForestFlow (its linear
            power), ignored by LaCE.

        Returns
        -------
        ndarray, shape (n_batch, n_z, n_k)
        """
        k_iMpc = np.asarray(k_iMpc, dtype=float)
        n_batch, n_z, n_k = k_iMpc.shape
        if self.forestflow:
            p1d = self.model.emulate_p1d_Mpc(zs, k_iMpc, inputs, cosmologies=cosmologies,
                                             integrator=self.integrator)
            return np.asarray(p1d).reshape(n_batch, n_z, n_k)
        names = getattr(self.model, "emu_params", None) or [name for name in inputs if name != "mF_fid"]
        flat = {name: np.asarray(inputs[name], dtype=float).reshape(-1) for name in names}
        p1d = self.model.emulate_p1d_Mpc(flat, k_iMpc.reshape(n_batch * n_z, n_k))
        return np.asarray(p1d).reshape(n_batch, n_z, n_k)

    def p1d_and_metal_moments_Mpc(self, zs, k_iMpc, inputs, cosmologies):
        """P1D and Kaiser metal moments in Mpc for a batch (ForestFlow only).

        One projection pass per point with the quadrature of the emulator
        (:attr:`integrator`, as :meth:`p1d_Mpc`); see
        :func:`cup1d.theory.projection.fused_projection_Mpc`.

        Returns
        -------
        p1d : ndarray, shape (n_batch, n_z, n_k)
        moments : dict of str to ndarray
            Each ``(n_batch, n_z, n_k)``.
        """
        if not self.forestflow:
            raise ValueError("the Kaiser metal model needs a ForestFlow emulator")
        from cup1d.theory.projection import fused_projection_Mpc

        k_iMpc = np.asarray(k_iMpc, dtype=float)
        n_batch, n_z, n_k = k_iMpc.shape
        arinyo = self.arinyo(inputs)
        p1d = np.zeros((n_batch, n_z, n_k))
        moments = None
        for index, cosmology in enumerate(cosmologies):
            self.model.set_linear_theory(zs, cosmology=cosmology)
            parameters = {name: np.asarray(values[index], dtype=float)[:, None, None]
                          for name, values in arinyo.items()}
            p1d[index], point_moments = fused_projection_Mpc(
                self.model.model_Arinyo, self.model.linear, zs, k_iMpc[index],
                parameters, self.integrator, moments=True)
            if moments is None:
                moments = {name: np.zeros((n_batch, n_z, n_k)) for name in point_moments}
            for name, values in point_moments.items():
                moments[name][index] = values
        return p1d, moments


def check_emulator_k_range(emulator, rows, dkms_diMpc):
    """Check the wavenumbers of the data and of the evaluation grids against training.

    The one setup check of native cup1d
    (:class:`cup1d.likelihood.likelihood.Likelihood`) and of the Cobaya theory
    of lya_interface. The theory is evaluated on grids that extend beyond the
    data bins (the fine grid of :class:`cup1d.utils.rebinning.Rebinning`,
    ``k_rebin_factor`` points per bin from ``(1 - k_rebin_margin)`` times the
    first lower bin edge to ``(1 + k_rebin_margin)`` times the last upper
    edge). Wavenumbers are converted to 1/Mpc with the fiducial ``M(z)``.

    Parameters
    ----------
    emulator : Emulator or object
        Emulator (wrapped by :func:`as_emulator`) with
        :attr:`Emulator.kmin_iMpc` and :attr:`Emulator.kmax_iMpc`.
    rows : iterable of tuple
        ``(data set, redshift, k_ikms_grid)`` or
        ``(data set, redshift, k_ikms_grid, k_ikms_data)``: the evaluated
        grid and, optionally, the data bins (s/km). Without data bins the
        grid is taken as the data.
    dkms_diMpc : callable
        ``dkms_diMpc(z)``: fiducial ``M(z) = H(z)/(1+z)`` in km/s/Mpc.

    Raises
    ------
    ValueError
        If a data bin lies above the largest training wavenumber (listing the
        data sets and redshifts); cut the data at smaller k (``kmax_ikms``).

    Warns
    -----
    UserWarning
        Once (MPI rank 0) each: if only the evaluation grid around the last
        data bins reaches above the largest training wavenumber (the emulator
        extrapolates a little there), and if a grid reaches below the smallest
        one (the emulator is assumed to extrapolate to large scales).
    """
    from cup1d.utils.warn_once import warn_once

    emulator = as_emulator(emulator)
    kmin, kmax = emulator.kmin_iMpc, emulator.kmax_iMpc
    data_above, grid_above, below = [], [], []
    for row in rows:
        key, z, k_grid = row[:3]
        k_grid = np.asarray(k_grid, dtype=float)
        k_data = np.asarray(row[3], dtype=float) if len(row) > 3 else k_grid
        conversion = float(np.asarray(dkms_diMpc(z)).reshape(-1)[0])
        low = float(k_grid.min()) * conversion
        high_grid, high_data = float(k_grid.max()) * conversion, float(k_data.max()) * conversion
        if kmax is not None and high_data > kmax:
            data_above.append(f"{key} z={z:.2f}: data k = {high_data:.3f}/Mpc")
        elif kmax is not None and high_grid > kmax:
            grid_above.append(f"{key} z={z:.2f}: grid k = {high_grid:.3f}/Mpc "
                              f"(data k = {high_data:.3f}/Mpc)")
        if kmin is not None and low < kmin:
            below.append(f"{key} z={z:.2f}: k = {low:.4f}/Mpc")
    if data_above:
        raise ValueError(
            f"the data reach above the training range of the emulator {emulator.label} "
            f"(kmax = {kmax}/Mpc, with the fiducial M(z)): " + "; ".join(data_above)
            + ". Cut the data at smaller k (kmax_ikms) or use another emulator."
        )
    if grid_above:
        warn_once(
            f"the evaluation grid around the last data bins reaches above the training "
            f"range of the emulator {emulator.label} (kmax = {kmax}/Mpc): it extrapolates "
            "a little there before the rebinning onto the data bins (the data themselves "
            "are inside; reduce k_rebin_margin or kmax_ikms to avoid it): "
            + "; ".join(grid_above),
            key=("emulator-above-kmax-grid", emulator.label),
        )
    if below:
        warn_once(
            f"the emulator {emulator.label} is evaluated below its smallest training "
            f"wavenumber (kmin = {kmin}/Mpc) and extrapolates there (assumed valid on "
            "large scales): " + "; ".join(below),
            key=("emulator-below-kmin", emulator.label),
        )


def set_emulator(emulator_label="lace_mpg", projection=None, **options):
    """Load a P1D emulator by its cup1d label (see :class:`Emulator`).

    Parameters
    ----------
    emulator_label : str, default="lace_mpg"
        cup1d emulator label (YAML ``emulator_label``).
    projection : mapping, optional
        ForestFlow P3D-to-P1D quadrature (YAML ``projection``); ignored by
        LaCE.
    **options
        Passed to :class:`Emulator`.
    """
    return Emulator(emulator_label, projection=projection, **options)


def as_emulator(emulator):
    """``emulator`` itself if it is an :class:`Emulator`, else wrapped in one.

    Lets the theory accept an already built LaCE or ForestFlow emulator (or a
    test double exposing the same methods).
    """
    if isinstance(emulator, Emulator):
        return emulator
    return Emulator(getattr(emulator, "emulator_label", "custom"), model=emulator)
