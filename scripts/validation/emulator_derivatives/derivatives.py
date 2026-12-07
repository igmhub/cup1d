"""Robustness of the emulator derivatives across (and beyond) the training domain.

For each emulator input (Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc) the
script walks a line through the centre of the training points, from below the
training minimum to above the maximum (beyond it by the DR1+hires
``hull_extend`` for Delta2_p and n_p, by 25% of the training range for the
IGM inputs), with the other inputs at the centre, and computes the
derivative d ln P1D / d input (central differences; d ln P / d ln Delta2_p
for the amplitude) as a function of k at
every position. A smooth emulator has derivatives that change slowly along
the line; a GP with a stationary kernel reverts to its mean far from the
training points, so its derivatives shrink there.

Delta2_p and n_p are set through the cosmology (As, ns solved at z = 3), as
ForestFlow projects with the linear power of the cosmology; the IGM inputs
are set directly.

    python scripts/validation/emulator_derivatives/derivatives.py \
        --emulators forest_mpg_gp lace_mpg --out $SCRATCH/emulator_derivatives

Outputs: ``derivatives_<emulator>.npz``, ``derivatives.png`` and a summary
table (mean |d ln P / d input| over k at each position, relative to the
centre). A change along a line can be physics (P1D is not linear in its
inputs) or the emulator: where two emulators trained on the same simulations
(forest_mpg_gp, lace_mpg) agree it is physics; where they part beyond the
training range it is the emulator.
"""
import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
CONFIGS = {
    "forest_mpg_gp": REPO / "configs/forecasts/DESIY1_QMLE3_mpgcen_forest_mpg_gp.yaml",
    "lace_mpg": REPO / "configs/forecasts/DESIY1_QMLE3_mpgcen_lace_mpg.yaml",
}
INPUTS = ["Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc"]
Z = 3.0
EXTEND = {"Delta2_p": 0.2, "n_p": 0.08}  # as configs/hires (hull_extend)
IGM_EXTRA = 0.25  # fraction of the training range beyond it, IGM inputs
N_POS = 21
REL_STEP = 0.01  # finite-difference step, fraction of the training range


class Evaluator:
    """ln P1D(k) of one emulator at z = Z for given emulator inputs."""

    def __init__(self, label, k_iMpc):
        from cup1d.configuration.args import Args
        from cup1d.inference.analysis import Analysis

        args = Args.from_yaml(CONFIGS[label], verbose=False)
        self.analysis = Analysis(args, create_output=False)
        self.theory = self.analysis.like.theory
        self.emulator = self.theory.emulator
        self.k = np.asarray(k_iMpc, dtype=float)
        fid = self.theory.fid_cosmo["cosmo"].get_primordial_params()
        self.As0, self.ns0 = fid["As"], fid["ns"]
        self.base_call = self.theory.get_emulator_calls([Z], like_params={}, return_dkms_diMpc=False)

    def linear(self, As, ns):
        call = self.theory.get_emulator_calls([Z], like_params={"As": As, "ns": ns},
                                              return_dkms_diMpc=False)
        return float(np.ravel(call["Delta2_p"])[0]), float(np.ravel(call["n_p"])[0])

    def solve_cosmology(self, delta2_p, n_p):
        """As, ns giving (Delta2_p, n_p) at Z (Newton in ln As and ns)."""
        lnA, ns = np.log(self.As0), self.ns0
        for _ in range(12):
            d0, n0 = self.linear(np.exp(lnA), ns)
            res = np.array([np.log(d0 / delta2_p), n0 - n_p])
            if np.max(np.abs(res)) < 1e-9:
                break
            h = 1e-4
            dA = self.linear(np.exp(lnA + h), ns)
            dn = self.linear(np.exp(lnA), ns + h)
            jac = np.array([
                [(np.log(dA[0]) - np.log(d0)) / h, (np.log(dn[0]) - np.log(d0)) / h],
                [(dA[1] - n0) / h, (dn[1] - n0) / h],
            ])
            lnA, ns = np.array([lnA, ns]) - np.linalg.solve(jac, res)
        return np.exp(lnA), ns

    def ln_p1d(self, points):
        """ln P1D for a list of input dicts (one per row)."""
        rows, cosmologies = [], []
        for point in points:
            As, ns = self.solve_cosmology(point["Delta2_p"], point["n_p"])
            call = self.theory.get_emulator_calls([Z], like_params={"As": As, "ns": ns},
                                                  return_dkms_diMpc=False)
            call = {name: np.ravel(np.asarray(value, dtype=float)).copy() for name, value in call.items()}
            for name in ("mF", "sigT_Mpc", "gamma", "kF_Mpc"):
                call[name][:] = point[name]
            rows.append(call)
            cosmologies.append(self.theory.get_cosmology({"As": As, "ns": ns}))
        inputs = {name: np.stack([row[name] for row in rows]) for name in rows[0]}
        k = np.broadcast_to(self.k, (len(points), 1, len(self.k)))
        p1d = self.emulator.p1d_Mpc([Z], k, inputs, cosmologies=cosmologies)
        return np.log(np.asarray(p1d)[:, 0, :])


def training_box(suite):
    from cup1d.emulator.utils_sims import get_training_hc

    params, points = get_training_hc(suite)[:2]
    points = np.asarray(points, dtype=float)
    cols = [list(params).index(name) for name in INPUTS]
    points = points[:, cols]
    return points.mean(0), points.min(0), points.max(0)


def lines(centre, low, high):
    """Positions along each input: below, inside and above the training range."""
    out = {}
    for i, name in enumerate(INPUTS):
        if name == "Delta2_p":
            lo, hi = low[i] * (1 - EXTEND[name]), high[i] * (1 + EXTEND[name])
        elif name == "n_p":
            lo, hi = low[i] - EXTEND[name], high[i] + EXTEND[name]
        else:
            span = high[i] - low[i]
            lo, hi = low[i] - IGM_EXTRA * span, high[i] + IGM_EXTRA * span
            if name == "mF":
                hi = min(hi, 0.97)  # LaCE mean-flux normalization ends at 0.979
            lo = max(lo, 1e-3) if name != "mF" else max(lo, 0.05)
        out[name] = np.linspace(lo, hi, N_POS)
    return out


def derivatives(evaluator, centre, low, high, positions):
    """d ln P / d input along each line: dict name -> (N_POS, n_k)."""
    out = {}
    for i, name in enumerate(INPUTS):
        step = REL_STEP * (high[i] - low[i])
        points = []
        for value in positions[name]:
            for sign in (-1, 1):
                point = dict(zip(INPUTS, centre))
                point[name] = value + sign * step
                points.append(point)
        lnp = evaluator.ln_p1d(points).reshape(N_POS, 2, -1)
        out[name] = (lnp[:, 1] - lnp[:, 0]) / (2 * step)
        if name == "Delta2_p":
            # d ln P / d ln Delta2_p: P ~ Delta2_p, so d ln P / d Delta2_p
            # grows as 1/Delta2_p for physical reasons alone
            out[name] *= positions[name][:, None]
        print(f"  {name} done", flush=True)
    return out


SHIFTS = np.linspace(-1.0, 1.0, 5)  # fractions of hull_extend


def extension_test(evaluator, n_points=30, seed=0):
    """Derivatives at training points shifted as hull_extend does.

    From ``n_points`` training inputs, n_p is shifted by ``SHIFTS * 0.08`` and
    Delta2_p scaled by ``1 + SHIFTS * 0.2`` (one at a time); at every shifted
    point, d ln P / d n_p and d ln P / d ln Delta2_p are computed. Returns
    ``{name: (n_points, len(SHIFTS), n_k)}``: what the extended hull admits
    vs the training point itself (shift 0).
    """
    from cup1d.emulator.utils_sims import get_training_hc

    params, points = get_training_hc(evaluator.emulator.suite)[:2]
    points = np.asarray(points, dtype=float)[:, [list(params).index(n) for n in INPUTS]]
    rng = np.random.default_rng(seed)
    rows = points[rng.choice(len(points), n_points, replace=False)]
    out = {}
    for name, step in (("n_p", 0.004), ("Delta2_p", 0.01)):
        col = INPUTS.index(name)
        batch = []
        for row in rows:
            for shift in SHIFTS:
                base = dict(zip(INPUTS, row))
                if name == "n_p":
                    base[name] = row[col] + shift * EXTEND[name]
                else:
                    base[name] = row[col] * (1 + shift * EXTEND[name])
                for sign in (-1, 1):
                    point = dict(base)
                    if name == "n_p":
                        point[name] = base[name] + sign * step
                    else:
                        point[name] = base[name] * (1 + sign * step)
                    batch.append(point)
        lnp = evaluator.ln_p1d(batch).reshape(n_points, len(SHIFTS), 2, -1)
        out[name] = (lnp[:, :, 1] - lnp[:, :, 0]) / (2 * step)  # per n_p, per ln Delta2_p
        print(f"  extension {name} done", flush=True)
    return out


def extension_summary(label, ext):
    print(f"\n{label}: derivative at the shifted training points vs at the point itself "
          f"(median over points of mean_k |d - d0| / mean_k |d0|); shifts in units of hull_extend")
    print("  shift:     " + " ".join(f"{v:+6.2f}" for v in SHIFTS))
    for name, d in ext.items():
        d0 = d[:, SHIFTS.tolist().index(0.0)]
        change = np.mean(np.abs(d - d0[:, None]), axis=2) / np.mean(np.abs(d0), axis=1)[:, None]
        med = np.median(change, axis=0)
        p84 = np.percentile(change, 84, axis=0)
        print(f"  {name:9s} " + " ".join(f"{m:6.2f}" for m in med) + "   (84%: "
              + " ".join(f"{m:.2f}" for m in p84) + ")")


FRACTIONS = np.array([0.05, 0.1, 0.2, 0.4])  # steps, fractions of the training std


def local_test(evaluator):
    """Derivatives near the centre: small steps from mpg_central at Z.

    The centre is the emulator input of the fiducial (mpg_central) cosmology
    and IGM at Z. Each input j is moved by +-FRACTIONS x its training standard
    deviation; at every moved point all six derivatives d ln P / d input_i are
    computed and compared with those at the centre. Points outside the
    training hull (margin 0.05, no extension) are flagged.

    Returns
    -------
    dict with ``d0`` (6, n_k), ``d`` (6 moved inputs, 2 signs, n_frac, 6, n_k),
    ``inside`` (6, 2, n_frac) and ``centre`` (6,).
    """
    from cup1d.emulator.hull import TrainingDomain
    from cup1d.emulator.utils_sims import get_training_hc

    params, points = get_training_hc(evaluator.emulator.suite)[:2]
    points = np.asarray(points, dtype=float)[:, [list(params).index(n) for n in INPUTS]]
    std = points.std(0)
    centre = np.array([float(np.ravel(evaluator.base_call[n])[0]) for n in INPUTS])
    domain = TrainingDomain(evaluator.emulator.suite, [Z], margin=0.05)
    steps = 0.01 * std  # finite-difference steps
    steps[0] = 0.01 * centre[0]  # relative for Delta2_p (log derivative)

    def all_derivatives(base):
        batch = []
        for i, name in enumerate(INPUTS):
            for sign in (-1, 1):
                point = dict(zip(INPUTS, base))
                point[name] = base[i] * (1 + sign * 0.01) if i == 0 else base[i] + sign * steps[i]
                batch.append(point)
        return batch

    bases = [centre]
    inside = np.zeros((len(INPUTS), 2, len(FRACTIONS)), dtype=bool)
    for j in range(len(INPUTS)):
        for a, sign in enumerate((-1, 1)):
            for b, frac in enumerate(FRACTIONS):
                base = centre.copy()
                base[j] += sign * frac * std[j]
                bases.append(base)
                inside[j, a, b] = domain.inside({n: np.array([v]) for n, v in zip(INPUTS, base)},
                                                count=False)
    batch = [point for base in bases for point in all_derivatives(base)]
    lnp = evaluator.ln_p1d(batch).reshape(len(bases), len(INPUTS), 2, -1)
    deriv = (lnp[:, :, 1] - lnp[:, :, 0])
    deriv /= np.where(np.arange(len(INPUTS)) == 0, 0.02, 2 * steps)[None, :, None]
    d0 = deriv[0]
    d = deriv[1:].reshape(len(INPUTS), 2, len(FRACTIONS), len(INPUTS), -1)
    return {"d0": d0, "d": d, "inside": inside, "centre": centre, "std": std}


def local_summary(label, res):
    d0, d, inside = res["d0"], res["d"], res["inside"]
    print(f"\n{label}: derivatives near the centre (mpg_central, z = {Z}).")
    print("  rows: derivative d ln P / d input_i; columns: step of input_j by +-f x training std;")
    print("  value: largest over j and sign of mean_k |d - d0| / mean_k |d0|  (* = a step outside the hull)")
    print("  f:          " + " ".join(f"{f:7.2f}" for f in FRACTIONS))
    for i, name in enumerate(INPUTS):
        change = np.mean(np.abs(d[:, :, :, i] - d0[i]), axis=-1) / np.mean(np.abs(d0[i]))
        worst = change.max(axis=(0, 1))
        flag = ["*" if not inside[:, :, b].all() else " " for b in range(len(FRACTIONS))]
        print(f"  {name:10s} " + " ".join(f"{w:6.3f}{f}" for w, f in zip(worst, flag)))
    print("  steps outside the hull (input j, f): "
          + ", ".join(f"{INPUTS[j]} {'-' if a == 0 else '+'}{FRACTIONS[b]}"
                      for j, a, b in zip(*np.where(~inside))) or "none")


def summary(label, deriv, positions, low, high):
    print(f"\n{label}: mean |d ln P / d input| over k, relative to the centre "
          "(positions: low end, training min, centre, training max, high end)")
    for i, name in enumerate(INPUTS):
        size = np.mean(np.abs(deriv[name]), axis=1)
        x = positions[name]
        centre_size = np.interp(0.5 * (low[i] + high[i]), x, size)
        at = [x[0], low[i], 0.5 * (low[i] + high[i]), high[i], x[-1]]
        rel = [np.interp(v, x, size) / centre_size for v in at]
        # shape change: correlation of the k dependence with the centre one
        ref = deriv[name][N_POS // 2]
        corr = [np.corrcoef(deriv[name][j], ref)[0, 1] for j in (0, N_POS - 1)]
        print(f"  {name:9s} " + " ".join(f"{r:6.2f}" for r in rel)
              + f"   shape corr. ends {corr[0]:+.2f} {corr[1]:+.2f}")


def figure(results, positions_all, boxes, out):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, (i, name) in zip(axes.ravel(), enumerate(INPUTS)):
        for label, deriv in results.items():
            x = positions_all[label][name]
            size = np.mean(np.abs(deriv[name]), axis=1)
            ax.plot(x, size / size[N_POS // 2], "o-", ms=3, label=label)
        low, high = boxes[next(iter(results))][1][i], boxes[next(iter(results))][2][i]
        ax.axvspan(low, high, color="0.85", zorder=0, label="training range")
        ax.set_xlabel(name)
        ax.set_ylabel(r"$\langle|d\ln P/d\theta|\rangle_k$ / centre")
    axes[0, 0].legend(fontsize=8)
    fig.suptitle(f"Emulator derivatives along lines through the training centre (z = {Z})")
    fig.tight_layout()
    fig.savefig(out / "derivatives.png", dpi=120)
    fig.savefig(out / "derivatives.pdf")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--emulators", nargs="+", default=["forest_mpg_gp", "lace_mpg"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--kmax", type=float, default=4.0, help="maximum k in 1/Mpc")
    parser.add_argument("--mode", choices=["local", "all"], default="local",
                        help="local: small steps around the centre only; all: also the lines and the hull-extension test")
    options = parser.parse_args()
    out = Path(options.out)
    out.mkdir(parents=True, exist_ok=True)
    k = np.geomspace(0.1, options.kmax, 40)
    results, positions_all, boxes = {}, {}, {}
    for label in options.emulators:
        print(f"== {label}", flush=True)
        evaluator = Evaluator(label, k)
        local = local_test(evaluator)
        np.savez(out / f"local_{label}.npz", fractions=FRACTIONS, k=k, **local)
        local_summary(label, local)
        if options.mode == "local":
            continue
        centre, low, high = training_box(evaluator.emulator.suite)
        positions = lines(centre, low, high)
        deriv = derivatives(evaluator, centre, low, high, positions)
        np.savez(out / f"derivatives_{label}.npz", k=k, inputs=INPUTS, centre=centre, low=low,
                 high=high, **{f"pos_{n}": positions[n] for n in INPUTS},
                 **{f"d_{n}": deriv[n] for n in INPUTS})
        summary(label, deriv, positions, low, high)
        ext = extension_test(evaluator)
        np.savez(out / f"extension_{label}.npz", shifts=SHIFTS, k=k, **ext)
        extension_summary(label, ext)
        results[label], positions_all[label], boxes[label] = deriv, positions, (centre, low, high)
    if results:
        figure(results, positions_all, boxes, out)
        print(f"\nfigure: {out / 'derivatives.png'}")


if __name__ == "__main__":
    main()
