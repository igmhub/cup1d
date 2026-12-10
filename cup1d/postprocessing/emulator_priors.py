"""Prior domains in the compressed linear-power parameter plane."""

from dataclasses import dataclass, field

import numpy as np

from cup1d.postprocessing.style import styled


@dataclass
class EmulatorPriorPlotter:
    """Construct and display MPG and Nyx emulator prior domains.

    The domains are obtained by mapping the rectangular ``A_s``--``n_s``
    prior ranges of each emulator into the ``Delta2_star``--``n_star`` plane:
    by default the priors of the fits with the cm2026 defaults (see
    :meth:`prior_ranges`), or ``ranges`` / :meth:`from_results`.
    The boundary is a concave hull of that mapped grid, matching the prior
    construction formerly implemented in the variations notebook.
    """

    z_star: float = 3.0
    kp_kms: float = 0.009
    grid_size: int = 50
    alpha: float = 1.0
    boundaries: dict = field(default_factory=dict, init=False)
    samples: dict = field(default_factory=dict, init=False)
    simulation_points: dict = field(default_factory=dict, init=False)

    ranges: dict | None = None
    synthetic: bool = False
    settings: dict | None = None

    @classmethod
    def from_results(cls, results, **kwargs):
        """Use the As--ns bounds of finished runs (``parameter_bounds`` of their results).

        Parameters
        ----------
        results : mapping
            ``{"mpg": path, "nyx": path}`` of ``minimizer_results.npy`` or
            ``sampler_results.npy`` files, one per emulator suite.
        **kwargs
            Other dataclass fields.

        Returns
        -------
        EmulatorPriorPlotter
        """
        ranges = {}
        for suite, path in results.items():
            payload = np.load(path, allow_pickle=True).item()
            bounds = payload["parameter_bounds"]
            if not isinstance(bounds, dict):
                bounds = dict(zip(payload["parameter_names"], bounds))
            ranges[suite] = {par: tuple(float(b) for b in bounds[par]) for par in ("As", "ns")}
        return cls(ranges=ranges, **kwargs)

    def prior_ranges(self, suite):
        """As and ns prior ranges of one suite.

        ``ranges`` when given; otherwise the ranges the fits use with the cm2026 defaults,
        of data or, with ``synthetic``, of mocks and forecasts (``cosmo_prior_nsigma``,
        ``cosmo_prior_expansion``, ``hull_extend``, ``fid_cosmo_label``; ``settings``
        overrides any of them, e.g. a run's configuration), computed by :func:`cup1d.theory.theory.primordial_prior_ranges` from the
        suite's training cosmologies.

        Parameters
        ----------
        suite : {"mpg", "nyx"}

        Returns
        -------
        dict
            ``{"As": (low, high), "ns": (low, high)}``.
        """
        if self.ranges is not None and suite in self.ranges:
            return self.ranges[suite]
        from cup1d.configuration.cm2026 import make_cm2026_defaults, make_cm2026_synth_defaults
        from cup1d.emulator.utils_sims import get_training_hc
        from lace.cosmo.cosmology import Cosmology

        from cup1d.theory.theory import primordial_prior_ranges

        defaults = make_cm2026_synth_defaults() if self.synthetic else make_cm2026_defaults()
        defaults.update(self.settings or {})
        cosmo = Cosmology(cosmo_label=defaults["fid_cosmo_label"])
        priors = primordial_prior_ranges(
            get_training_hc(suite)[2], cosmo, self.z_star, self.kp_kms,
            expansion=defaults["cosmo_prior_expansion"], nsigma=defaults["cosmo_prior_nsigma"],
            hull_extend=defaults["hull_extend"],
        )
        return {par: tuple(float(v) for v in priors[par]) for par in ("As", "ns")}

    def compute_priors(self):
        """Compute mapped MPG and Nyx prior boundaries.

        Returns
        -------
        dict[str, ndarray]
            Closed alpha-shape boundaries with shape ``(n_boundary, 2)`` in
            ``(Delta2_star, n_star)`` coordinates.
        """

        self._set_fiducial_cosmology()
        for emulator in ("mpg", "nyx"):
            ranges = self.prior_ranges(emulator)
            self.samples[emulator] = self._map_primordial_grid(ranges)
            self.boundaries[emulator] = self._concave_hull(
                self.samples[emulator]
            )
            self.simulation_points[emulator] = self._simulation_points(emulator)
        return self.boundaries

    @styled
    def plot_priors(self, ax=None, show_simulations=True):
        """Plot MPG and Nyx prior boundaries in star-parameter coordinates.

        Parameters
        ----------
        ax : matplotlib.axes.Axes, optional
            Existing axes; a new figure and axes are created when omitted.
        show_simulations : bool, default: True
            Scatter training-simulation cosmologies inside each boundary.

        Returns
        -------
        matplotlib.axes.Axes
            Axes containing the prior boundaries.
        """

        if not self.boundaries:
            self.compute_priors()
        if ax is None:
            import matplotlib.pyplot as plt

            _, ax = plt.subplots(figsize=(7, 5))

        styles = {"mpg": ("C0", "MPG"), "nyx": ("C1", "Nyx")}
        for emulator, (color, label) in styles.items():
            boundary = self.boundaries[emulator]
            ax.plot(boundary[:, 0], boundary[:, 1], color=color, label=label)
            if show_simulations:
                points = self.simulation_points[emulator]
                ax.scatter(points[:, 0], points[:, 1], color=color, s=22)

        ax.set_xlabel(r"$\Delta^2_\star$")
        ax.set_ylabel(r"$n_\star$")
        ax.legend(frameon=False)
        return ax

    def _set_fiducial_cosmology(self):
        """Initialize the CAMB-derived reference for primordial-grid mapping.

        Notes
        -----
        Sets private fiducial star parameters and the pivot wavenumber in
        ``1 / Mpc`` used by :meth:`_map_primordial_grid`.
        """

        from lace.cosmo.cosmology import Cosmology

        cosmology = Cosmology(cosmo_params_dict=dict(
            H0=67.66,
            mnu=0.0,
            omch2=0.119,
            ombh2=0.0224,
            omk=0.0,
            As=2.105e-09,
            ns=0.9665,
            nrun=0.0,
            pivot_scalar=0.05,
            w=-1,
        ))
        star_params = cosmology.get_linP_kms_params(self.z_star, self.kp_kms)
        self._fiducial = {
            "As": 2.105e-09,
            "ns": 0.9665,
            "nrun": 0.0,
            **star_params,
        }
        self._kp_mpc = self.kp_kms * cosmology.get_dkms_diMpc(self.z_star)

    def _map_primordial_grid(self, ranges):
        """Map a rectangular primordial ``As``--``ns`` grid into star space.

        Parameters
        ----------
        ranges : mapping
            ``As`` and ``ns`` lower/upper bounds defining the emulator domain.

        Returns
        -------
        ndarray
            Mapped samples with shape ``(grid_size**2, 2)`` in
            ``(Delta2_star, n_star)`` coordinates.
        """

        amplitudes = np.linspace(*ranges["As"], self.grid_size)
        tilts = np.linspace(*ranges["ns"], self.grid_size)
        amplitude_grid, tilt_grid = np.meshgrid(amplitudes, tilts)
        log_pivot_ratio = np.log(self._kp_mpc / 0.05)
        delta_tilt = tilt_grid.ravel() - self._fiducial["ns"]
        log_amplitude_ratio = np.log(
            amplitude_grid.ravel() / self._fiducial["As"]
        )
        delta2_star = self._fiducial["Delta2_star"] * np.exp(
            log_amplitude_ratio + delta_tilt * log_pivot_ratio
        )
        n_star = self._fiducial["n_star"] + delta_tilt
        return np.column_stack((delta2_star, n_star))

    def _simulation_points(self, emulator):
        """Return retained training-simulation cosmologies in star space.

        Parameters
        ----------
        emulator : {"mpg", "nyx"}
            Simulation suite whose labels are filtered.

        Returns
        -------
        ndarray
            Simulation points with shape ``(n_simulations, 2)`` in
            ``(Delta2_star, n_star)`` coordinates.
        """

        from cup1d.theory.cosmology import set_cosmo

        cosmologies = set_cosmo(f"{emulator}_0", return_all=True)
        points = []
        for label, cosmology in cosmologies.items():
            if emulator == "mpg":
                include = label[-1].isdigit() or label == "mpg_central"
            else:
                include = (
                    (label[-1].isdigit() and label != "accel2")
                    or label == "nyx_central"
                ) and not label.endswith("14")
            if include:
                star = cosmology["star_params"]
                points.append((star["Delta2_star"], star["n_star"]))
        return np.asarray(points)

    def _concave_hull(self, points):
        """Return the exterior polygon of an alpha shape.

        Parameters
        ----------
        points : ndarray
            Two-dimensional points with shape ``(n_points, 2)``.

        Returns
        -------
        ndarray
            Closed exterior boundary coordinates with shape ``(n_boundary, 2)``.

        Raises
        ------
        ImportError
            If optional ``alphashape`` support is not installed.
        ValueError
            If the alpha shape is not polygonal.
        """

        try:
            import alphashape
            from shapely.geometry import MultiPolygon, Polygon
        except ImportError as error:
            raise ImportError(
                "Computing emulator prior boundaries requires alphashape."
            ) from error

        shape = alphashape.alphashape(points, self.alpha)
        if isinstance(shape, Polygon):
            return np.asarray(shape.exterior.coords)
        if isinstance(shape, MultiPolygon):
            largest = max(shape.geoms, key=lambda polygon: polygon.area)
            return np.asarray(largest.exterior.coords)
        raise ValueError("The alpha shape did not produce a polygonal boundary.")
