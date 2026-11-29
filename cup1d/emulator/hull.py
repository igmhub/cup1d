"""Training domain of the emulators: pairwise convex hulls of the training inputs.

:class:`TrainingDomain` is the one implementation used by native cup1d
(:class:`cup1d.theory.theory.Theory`) and by the Cobaya theory of
lya_interface: it builds the hull from the emulator's training suite, the
redshifts and the margin, checks points, counts the checks and the points
outside, and applies the ``hull_reject`` policy.
"""

import numpy as np
import os
from scipy.spatial import ConvexHull
from lace.configuration import get_nyx_path

from cup1d.utils.utils import get_path_repo


def in_hull(hull, p):
    """Return membership flags for points in a two-dimensional convex hull.

    Parameters
    ----------
    hull : scipy.spatial.ConvexHull
        Hull augmented with the equation arrays used by cup1d.
    p : numpy.ndarray
        Points with shape ``(npoint, 2)``.

    Returns
    -------
    numpy.ndarray
        Boolean membership flags.
    """
    return np.all(hull.eq @ p.T + hull.eq2[:, : p.shape[0]] <= hull.tol, 0)


class Hull(object):
    """Represent expanded emulator-domain convex hulls.

    By default the class builds every two-dimensional projection used for
    inexpensive domain checks. ``multi_dim=True`` instead uses a persisted or
    newly calculated full-dimensional hull.
    """

    def __init__(
        self,
        zs=None,
        data_hull=None,
        suite="mpg",
        save=False,
        extra_factor=1.0,
        mpg_version="Cabayol23",
        nyx_version="Jul2024",
        recompute=False,
        tol=1e-12,
        multi_dim=False,
    ):
        """Build projected or full-dimensional emulator-domain hulls.

        Parameters
        ----------
        zs : array_like
            Emulator redshift grid; its length is used by projected hulls.
        data_hull : ndarray, shape (n_points, n_parameters)
            Training-set emulator inputs.
        suite : {"mpg", "nyx"}, default: "mpg"
            Simulation suite selecting the expected parameter names.
        save : bool, default: False
            Save a newly computed full-dimensional hull.
        extra_factor : float, default: 1.0
            Expansion factor applied about the training-point mean.
        mpg_version, nyx_version : str
            Identifiers used for full-hull cache filenames.
        recompute : bool, default: False
            Ignore a cached full-dimensional hull.
        tol : float, default: 1e-12
            Numerical tolerance for projected-hull membership tests.
        multi_dim : bool, default: False
            Use one full-dimensional hull rather than all pairwise projections.
        """

        self.nz = len(zs)
        self.zs = zs
        self.tol = tol
        if suite == "mpg":
            self.params = [
                "Delta2_p",
                "n_p",
                "mF",
                "sigT_Mpc",
                "gamma",
                "kF_Mpc",
            ]
        elif suite == "nyx":
            self.params = [
                "Delta2_p",
                "n_p",
                "alpha_p",
                "mF",
                "sigT_Mpc",
                "gamma",
                "kF_Mpc",
            ]

        if multi_dim == True:
            self.hull = None
            if recompute == False:
                if suite == "mpg":
                    self.hull = self.load_hull(suite, mpg_version=mpg_version)
                elif suite == "nyx":
                    self.hull = self.load_hull(suite, nyx_version=nyx_version)

            if self.hull is None:
                self.hull = self.set_hull(data_hull, extra_factor=extra_factor)
                if save:
                    self.save_hull(
                        suite, mpg_version=mpg_version, nyx_version=nyx_version
                    )
            self.set_in_hull(zs)
        else:
            self.hulls = self.set_hulls(data_hull, extra_factor=extra_factor)

    def set_hulls(self, points, extra_factor=1.0):
        """Build expanded pairwise projected hulls for training parameters.

        Parameters
        ----------
        points : ndarray, shape (n_points, n_parameters)
            Training-set inputs.
        extra_factor : float, default: 1.0
            Expansion factor about each projected-data mean.

        Returns
        -------
        list of scipy.spatial.ConvexHull
            Hulls annotated with their parameter-column indices.
        """
        int_factor = extra_factor - 0.01

        hulls = []
        for jj0 in range(points.shape[1]):
            for jj1 in range(points.shape[1]):
                if jj1 >= jj0:
                    continue

                data_hull = points[:, [jj0, jj1]]

                mean = data_hull.mean(axis=0)
                int_data = int_factor * (data_hull - mean) + mean
                ext_data = extra_factor * (data_hull - mean) + mean
                hull = ConvexHull(int_data)
                hull.eq = hull.equations[:, :-1]
                hull.eq2 = np.repeat(
                    hull.equations[:, -1][None, :], data_hull.shape[0], axis=0
                ).T
                hull.tol = self.tol

                mask = in_hull(hull, ext_data) == False
                data_for_hull = ext_data[mask]

                hull_2d = ConvexHull(data_for_hull)
                hull_2d.eq = hull_2d.equations[:, :-1]
                hull_2d.eq2 = np.repeat(
                    hull_2d.equations[:, -1][None, :], self.nz, axis=0
                ).T
                hull_2d.tol = self.tol
                hull_2d.dim0 = jj0
                hull_2d.dim1 = jj1
                hulls.append(hull_2d)

        return hulls

    def in_hulls(self, p):
        """Return whether all points lie in every pairwise projected hull.

        Parameters
        ----------
        p : ndarray, shape (n_points, n_parameters)
            Points to test.

        Returns
        -------
        bool
            True only when all point-projection combinations are admitted.
        """
        for jj in range(len(self.hulls)):
            res = in_hull(
                self.hulls[jj], p[:, [self.hulls[jj].dim0, self.hulls[jj].dim1]]
            )
            if res.all() == False:
                return False

        return True

    def set_hull(self, data_hull, extra_factor=1.050):
        """Build an expanded full-dimensional hull from training points.

        Parameters
        ----------
        data_hull : ndarray, shape (n_points, n_parameters)
            Training-set inputs.
        extra_factor : float, default: 1.050
            Expansion factor about the training-set mean.

        Returns
        -------
        scipy.spatial.ConvexHull
            Convex hull enclosing the expanded exterior points.
        """
        int_factor = extra_factor - 1e-3
        mean = data_hull.mean(axis=0)
        int_data = int_factor * (data_hull - mean) + mean
        ext_data = extra_factor * (data_hull - mean) + mean
        hull = ConvexHull(int_data)

        data_for_hull = []
        for ii in range(ext_data.shape[0]):
            if self._in_hull(hull, ext_data[ii]) == False:
                data_for_hull.append(ext_data[ii])
        data_for_hull = np.vstack(data_for_hull)

        return ConvexHull(data_for_hull)

    def _in_hull(self, hull, point):
        """Test one point against a full-dimensional hull's face equations.

        Parameters
        ----------
        hull : scipy.spatial.ConvexHull
            Full-dimensional hull to test.
        point : array_like, shape (n_parameters,)
            Point to test.

        Returns
        -------
        bool
            Whether the point satisfies every hull half-space.
        """
        return np.all(
            np.dot(hull.equations[:, :-1], point) + hull.equations[:, -1] <= 0
        )

    def save_hull(self, suite, mpg_version="Cabayol23", nyx_version="Jul2024"):
        """Save the full-dimensional hull for a simulation suite.

        Parameters
        ----------
        suite : {"mpg", "nyx"}
            Simulation suite selecting the output location.
        mpg_version, nyx_version : str
            Version strings included in the suite-specific filename.
        """
        if suite == "nyx":
            folder = get_nyx_path()
            fname = os.path.join(folder, "hull_Nyx23_" + nyx_version + ".npy")
        elif suite == "mpg":
            folder = os.path.join(get_path_repo("cup1d"), "data", "hull")
            fname = os.path.join(folder, "hull_" + mpg_version + ".npy")

        np.save(fname, vars(self.hull))

    def load_hull(self, suite, mpg_version="Cabayol23", nyx_version="Jul2024"):
        """Load a previously saved full-dimensional suite hull.

        Parameters
        ----------
        suite : {"mpg", "nyx"}
            Simulation suite selecting the cache location.
        mpg_version, nyx_version : str
            Version strings included in the suite-specific filename.

        Returns
        -------
        scipy.spatial.ConvexHull or None
            Reconstructed hull, or ``None`` when no cache exists.
        """
        if suite == "nyx":
            folder = get_nyx_path()
            fname = os.path.join(folder, "hull_Nyx23_" + nyx_version + ".npy")
        elif suite == "mpg":
            folder = os.path.join(get_path_repo("cup1d"), "data", "hull")
            fname = os.path.join(folder, "hull_" + mpg_version + ".npy")

        if not os.path.exists(fname):
            return None

        vars_hull = np.load(fname, allow_pickle=True).item()

        # create a tiny hull to fill it with that stored in disk
        hull = ConvexHull(vars_hull["_points"][:50])
        for key in vars_hull.keys():
            setattr(hull, key, vars_hull[key])

        return hull



class TrainingDomain:
    """Training hull of an emulator at given redshifts, with its policy and counters.

    Parameters
    ----------
    suite : str
        Training suite (``"mpg"`` or ``"nyx"``; ``Emulator.suite``).
    zs : array_like
        Redshifts at which every point is checked.
    margin : float, default: 0.05
        Fractional expansion of every pairwise hull about the mean of the
        training points (YAML ``hull_margin``; 0 is the strict hull).
    reject : bool, default: True
        Reject points outside (YAML ``hull_reject``); ``False`` keeps them
        (the emulator extrapolates), warns once and only counts them.
    points : ndarray, optional
        Training inputs ``(n_points, n_parameters)``; by default those of
        :func:`cup1d.emulator.utils_sims.get_training_hc` for ``suite``.

    Attributes
    ----------
    hull : Hull
        The pairwise hulls (``hull.params``: input names in column order).
    checks, outside : int
        Number of points checked and found outside.
    """

    def __init__(self, suite, zs, margin=0.05, reject=True, points=None):
        if points is None:
            from cup1d.emulator.utils_sims import get_training_hc

            points = get_training_hc(suite)[1]
        self.suite = suite
        self.zs = np.atleast_1d(np.asarray(zs, dtype=float))
        self.margin = float(margin)
        self.reject = bool(reject)
        self.hull = Hull(zs=self.zs, data_hull=points, suite=suite, extra_factor=1.0 + self.margin)
        self.checks = 0
        self.outside = 0

    @classmethod
    def for_emulator(cls, emulator, zs, margin=0.05, reject=True):
        """Training domain of an emulator (its ``suite``) at redshifts ``zs``."""
        return cls(emulator.suite, zs, margin=margin, reject=reject)

    @property
    def params(self):
        """Emulator inputs of the hull, in column order."""
        return self.hull.params

    @property
    def outside_fraction(self):
        """Fraction of the checked points outside the hull (NaN before any check)."""
        return self.outside / self.checks if self.checks else np.nan

    def _points(self, emu_call):
        """``(n_z, n_params)`` array of the hull inputs of one point."""
        return np.column_stack([np.asarray(emu_call[name], dtype=float).reshape(-1)
                                for name in self.hull.params])

    def inside(self, emu_call, count=True):
        """Whether the inputs of one point are inside every pairwise hull.

        Parameters
        ----------
        emu_call : mapping
            Emulator inputs of one point, one value per redshift of ``zs``.
        count : bool, default: True
            Add the point to :attr:`checks` (and :attr:`outside`).

        Returns
        -------
        bool
        """
        inside = bool(self.hull.in_hulls(self._points(emu_call)))
        if count:
            self.checks += 1
            self.outside += not inside
        return inside

    def admit(self, emu_call):
        """Check and count one point and apply the policy.

        Returns
        -------
        bool
            ``True`` if the point is inside, or outside with ``reject``
            false (then a warning is issued once, MPI rank 0).
        """
        if self.inside(emu_call):
            return True
        if self.reject:
            return False
        from cup1d.utils.warn_once import warn_once

        warn_once(
            "a point has emulator inputs outside the training hull: kept "
            "(hull_reject: false), the emulator extrapolates there; the "
            "fraction is reported with the fit",
            key="outside_training_hull",
        )
        return True

    def violations(self, emu_call, zs=None):
        """Pairs of inputs (and redshifts) outside the hull for one point.

        Parameters
        ----------
        emu_call : mapping
            Emulator inputs of one point, one value per redshift.
        zs : array_like, optional
            Redshifts of ``emu_call`` (default: :attr:`zs`).

        Returns
        -------
        list of tuple
            ``(input_1, input_2, redshifts)`` for every violated projection.
        """
        points = self._points(emu_call)
        zs = self.zs if zs is None else np.atleast_1d(np.asarray(zs, dtype=float))
        out = []
        for projection in self.hull.hulls:
            inside = in_hull(projection, points[:, [projection.dim0, projection.dim1]])
            if not inside.all():
                out.append((self.hull.params[projection.dim0], self.hull.params[projection.dim1],
                            [round(float(z), 2) for z in zs[~inside]]))
        return out
