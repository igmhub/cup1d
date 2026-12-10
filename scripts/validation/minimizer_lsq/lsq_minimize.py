"""Least-squares minimizer of a cup1d fit (trust-region reflective, scipy.optimize.least_squares).

The minimizer of cup1d is Nelder-Mead with restarts on -log posterior. The objective is a sum of
squares: chi2 = r^T C^-1 r with a fixed covariance C (data + emulator + extra covariance, set once
by ``Likelihood.set_icov``), plus Gaussian priors and flat bounds. Writing it as whitened residuals,
W r with C^-1 = W^T W (W = L^T, L the Cholesky factor of C^-1), plus (value - mean) / sigma for each
Gaussian prior, lets a trust-region least-squares solver use the Jacobian (finite differences here,
one likelihood call per free parameter) and follow curved, flat valleys, where Nelder-Mead stalls.

Points outside the emulator training hull get residuals of 1e3 (a wall, as for Nelder-Mead;
``--no_hull_wall`` lets the fit extrapolate instead). If the minimum is still outside the hull,
a Nelder-Mead polish with the hull on starts from the accepted point closest to it on the segment
back to the start (``--no_polish``
skips it). No
analytic marginalization is supported (none in the mock configurations).

Usage (from the cup1d repository, login node)::

    python scripts/validation/minimizer_lsq/lsq_minimize.py <config.yaml> --start wrong_truth \\
        --path_out $SCRATCH/minimizer_lsq/mpg_reio_wrong_truth [--extra_cov <cv.npz>]

Starts: ``wrong_truth`` true cosmology and contaminants, fiducial (= mpg_central) IGM, the start
of the MPG minimizers before 2026-12-10 (problem #23); ``true_igm`` the same with the simulation's
own IGM histories (``igm_truth.start_at_true_igm``); ``fiducial`` the centre of the configuration.
"""

import argparse
import contextlib
import io
import os
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "scripts" / "validation" / "cosmic_variance"))
sys.path.insert(0, str(REPO / "scripts" / "data"))


def whitening_blocks(like):
    """[(keys, W, data)]: the residual blocks of the chi2 and their whitening W (C^-1 = W^T W).

    Mirrors ``Likelihood.log_like_rows`` for a joint fit (no zmask): one joint block for the
    correlated data sets, then each other data set with its full covariance, or by redshift.
    """
    blocks = []
    joint = getattr(like, "joint_keys", None) or []
    if joint:
        data = np.concatenate([like.data[k].full_P1D_kms for k in joint])
        blocks.append((("joint", tuple(joint)), cholesky(like.joint_icov_P1D_kms, lower=True).T, data))
    for key in like.Rebin_data.zs:
        if key in joint:
            continue
        full = like.full_icov_P1D_kms.get(key)
        if full is not None:
            blocks.append((("full", key), cholesky(full, lower=True).T, like.data[key].full_P1D_kms))
        else:
            for iz in range(len(like.data[key].z)):
                blocks.append((("z", key, iz), cholesky(like.icov_P1D_kms[key][iz], lower=True).T,
                               np.asarray(like.data[key].P1D_kms[iz])))
    return blocks


class Residuals:
    """Whitened residuals of a fit as a function of the free unit-cube coordinates."""

    def __init__(self, analysis, cube0, free, hull_wall=True):
        from cup1d.likelihood import parameter as parameter_space

        self.ps = parameter_space
        self.like = analysis.like
        self.cube0 = np.asarray(cube0, dtype=float)
        self.free = np.asarray(free, dtype=int)
        self.blocks = whitening_blocks(self.like)
        self.names = list(self.like.free_params)
        gp = self.like.Gauss_priors
        self.gauss = None if gp is None else (np.asarray(self.like.Gauss_priors_mean), np.asarray(gp))
        self.n_res = sum(len(b[2]) for b in self.blocks) + (0 if self.gauss is None else int(np.sum(np.isfinite(self.gauss[1]) & (self.gauss[1] > 0))))
        self.ncalls = 0
        # outside the training hull (or rejected by the star priors): residuals of 1e3, a wall the trust
        # region does not cross (as -log P = inf for Nelder-Mead)
        self.hull_wall = hull_wall

    def full_cube(self, x):
        cube = self.cube0.copy()
        cube[self.free] = x
        return cube

    def values(self, x):
        return self.ps.values_from_cube(self.like.free_params, self.full_cube(x))

    def __call__(self, x):
        self.ncalls += 1
        vals = self.values(x)
        out = self.like.get_p1d_kms(vals, apply_hull=self.hull_wall)
        if out is None:
            return np.full(self.n_res, 1e3)
        pred = out[0]
        res = []
        for tag, w, data in self.blocks:
            if tag[0] == "joint":
                model = np.concatenate([np.concatenate(pred[k]) for k in tag[1]])
            elif tag[0] == "full":
                model = np.concatenate(pred[tag[1]])
            else:
                model = np.asarray(pred[tag[1]][tag[2]])
            res.append(w @ (data - model))
        if self.gauss is not None:
            mean, sig = self.gauss
            v = np.asarray([vals[n] for n in self.names])
            ok = np.isfinite(sig) & (sig > 0)
            res.append((v[ok] - mean[ok]) / sig[ok])
        r = np.concatenate(res)
        return np.where(np.isfinite(r), r, 1e3)


def report_shifts(like, fitter, cube, label):
    """Delta2_star and n_star at ``cube`` against the truth, in DR1+hires shift widths."""
    fitter.set_mle(cube, 0.0, force=True)
    truth = like.truth.get("like_params", {}) if like.truth else {}
    text = []
    for par, width in (("Delta2_star", 0.0428), ("n_star", 0.0390)):
        t, m = truth.get(par), fitter.mle_cosmo[par]
        text.append(f"{par} {m:.5f} ({(m - t) / width:+.2f} sigma)")
    print(f"  {label}: " + ", ".join(text), flush=True)


def start_cube(analysis, kind):
    """Unit-cube start point (see the module docstring)."""
    fitter, like = analysis.fitter, analysis.like
    pars = fitter.initial_parameters()
    if kind != "fiducial":
        truth = like.truth.get("like_params", {})
        igm_prefixes = ("tau_eff", "sigT_kms", "gamma", "kF_kms")
        for name in pars:
            value = truth.get(name)
            if name.startswith(igm_prefixes):
                continue  # wrong_truth: fiducial IGM (identity coefficients)
            if value is not None and np.isfinite(value):
                pars[name]["value"] = float(np.clip(value, pars[name]["min_value"], pars[name]["max_value"]))
        if kind == "true_igm":
            from igm_truth import start_at_true_igm

            pars = start_at_true_igm(analysis, pars, like.truth["igm"])
    return fitter.sampling_point_from_parameters({n: p["value"] for n, p in pars.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config", nargs="?", help="YAML (not with --start results)")
    parser.add_argument("--start", choices=("wrong_truth", "true_igm", "fiducial", "results"), default="wrong_truth")
    parser.add_argument("--path_out", required=True)
    parser.add_argument("--results", default=None,
                        help="minimizer_results.npy: rebuild its analysis (same configuration, extra covariance and overrides) "
                             "instead of the YAML; with --start results, start at its minimum")
    parser.add_argument("--extra_cov", default=None)
    parser.add_argument("--cube_from", default=None,
                        help="with a YAML: start at the minimum (unit cube) of this minimizer_results.npy (same free "
                             "parameters), e.g. a fit without the extra covariance")
    parser.add_argument("--mock_p1d_file", default=None,
                        help="npz replacing the simulation P1D of the mock (cup1d mock_p1d_file), e.g. emulator-exact mocks")
    parser.add_argument("--max_nfev", type=int, default=200, help="Jacobian evaluations (each: n_free + 1 calls)")
    parser.add_argument("--diff_step", type=float, default=1e-3, help="relative finite-difference step (unit cube)")
    parser.add_argument("--no_hull_wall", action="store_true",
                        help="evaluate the emulator outside the training hull during the fit (default: a wall)")
    parser.add_argument("--no_polish", action="store_true",
                        help="skip the Nelder-Mead polish with the hull on when the minimum is outside the hull")
    parser.add_argument("--fix_cosmo", action="store_true")
    parser.add_argument("--fix_cont", action="store_true")
    arguments = parser.parse_args()

    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    if arguments.results:
        # the analysis of an earlier result (same configuration, extra covariance and overrides)
        with contextlib.redirect_stdout(io.StringIO()):
            analysis = Analysis.from_results(os.path.expandvars(arguments.results))
        fitter, like = analysis.fitter, analysis.like
        print(f"analysis of {arguments.results}: stored chi2 {fitter.mle_chi2:.3f}", flush=True)
        if arguments.start == "results":
            cube0 = np.asarray(fitter.mle_cube, dtype=float)
        else:
            cube0 = start_cube(analysis, arguments.start)
        fitter.save_directory = arguments.path_out
        os.makedirs(arguments.path_out, exist_ok=True)
    else:
        # emulator-exact mocks: no CH24 smoothing (it moves a smooth P1D by up to 0.8% at the lowest k)
        extra = {"mock_p1d_file": arguments.mock_p1d_file, "apply_smoothing": False} if arguments.mock_p1d_file else {}
        args = Args.from_yaml(arguments.config, verbose=False, path_out=arguments.path_out, out_folder=None,
                              extra_cov_file=arguments.extra_cov, **extra)
        with contextlib.redirect_stdout(io.StringIO()):
            analysis = Analysis(args, out_folder=args.out_folder)
        fitter, like = analysis.fitter, analysis.like
        if arguments.cube_from:
            cube0 = np.asarray(np.load(os.path.expandvars(arguments.cube_from), allow_pickle=True).item()["fit"]["mle_cube"],
                               dtype=float)
            print(f"start at the minimum of {arguments.cube_from}", flush=True)
        else:
            cube0 = start_cube(analysis, arguments.start)
    names = list(like.free_params)
    held = set()
    if arguments.fix_cosmo:
        held |= {"As", "ns"}
    if arguments.fix_cont:
        held |= {n for n in names if not n.startswith(("tau_eff", "sigT_kms", "gamma", "kF_kms", "As", "ns"))}
    free = [i for i, n in enumerate(names) if n not in held]
    fun = Residuals(analysis, cube0, free, hull_wall=not arguments.no_hull_wall)
    chi2_start = like.get_chi2(fun.values(cube0[free]))
    r0 = fun(cube0[free])
    print(f"start {arguments.start}: chi2 {chi2_start:.2f}; sum of squared residuals {np.sum(r0 ** 2):.2f} "
          f"({len(free)} free parameters, {fun.n_res} residuals)", flush=True)
    t0 = time.time()
    sol = least_squares(fun, np.clip(cube0[free], 1e-6, 1 - 1e-6), bounds=(0, 1), method="trf",
                        x_scale="jac", diff_step=arguments.diff_step, max_nfev=arguments.max_nfev,
                        ftol=1e-10, xtol=1e-10, gtol=1e-10, verbose=1)
    dt = time.time() - t0
    cube = fun.full_cube(sol.x)
    chi2 = like.get_chi2(fun.values(sol.x))
    print(f"least squares done: chi2 {chi2:.3f} (sum of squares {2 * sol.cost:.3f}), status {sol.status} "
          f"({sol.message}), {sol.nfev} steps, {fun.ncalls} likelihood calls, {dt:.0f} s", flush=True)
    print(fitter.training_hull_report(cube), flush=True)
    report_shifts(like, fitter, cube, "least squares (no hull)")
    if not np.isfinite(chi2) and not arguments.no_polish:
        # outside the training hull (or another rejection): Nelder-Mead with the hull on, from the
        # closest accepted point (Fitter.admissible_start, inside run_minimizer), other coordinates
        # held as in the least-squares fit
        for i, n in enumerate(names):
            like.free_params[n]["fixed"] = i not in free
        t0 = time.time()
        # closest accepted point on the segment back to the start (accepted), by bisection
        low, high = 0.0, 1.0
        for _ in range(20):
            mid = 0.5 * (low + high)
            if np.isfinite(fitter.get_chi2(cube + mid * (cube0 - cube))):
                high = mid
            else:
                low = mid
        cube = cube + high * (cube0 - cube)
        print(f"polish start {high:.4f} of the way back to the start: chi2 {fitter.get_chi2(cube):.3f}", flush=True)
        fitter.run_minimizer(log_func_minimize=fitter.minus_log_prob, p0=cube, mask_pars=bool(held),
                             restart=True)
        cube, chi2 = np.asarray(fitter.mle_cube), fitter.mle_chi2
        print(f"hull polish (Nelder-Mead) done: chi2 {chi2:.3f}, {time.time() - t0:.0f} s", flush=True)
        print(fitter.training_hull_report(cube), flush=True)
    fitter.set_mle(cube, chi2, force=True)
    report_shifts(like, fitter, cube, "final")
    fitter.save_minimizer_results()
    print(f"saved in {fitter.save_directory}", flush=True)


if __name__ == "__main__":
    main()
