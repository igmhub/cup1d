"""Derivatives of the emulator P1D with respect to each input, across the training space.

    python scripts/validation/emulator_eval/derivatives.py <label> [<label> ...]

d ln P1D / d u_i, with u_i each input in units of its training standard deviation (ln for Delta2_p and
kF_filt_Mpc, linear otherwise), by central differences (step 0.02 sd) at every snapshot of the 30 hypercube
simulations, mpg_central, mpg_seed and mpg_reio (original mean flux). The Delta2_p derivative includes the linear
power: the input and the linear power move together (total derivative); for n_p only the emulator input moves
(the linear-power shape at fixed snapshot is not changed: emulator part only).

Scores (written to $SCRATCH/emulator_eval/<label>/derivatives.json, arrays in derivatives.npz):
- spread: at fixed redshift, the standard deviation over the hypercube snapshots divided by the rms of the
  derivative, median over redshifts, at k = 1 and 3 /Mpc. Small: the derivative is nearly universal.
- igm_r2 (cosmology inputs only): R^2 of a linear regression of the derivative on the IGM inputs (mF, sigT, gamma,
  kF) over the hypercube snapshots at fixed redshift, median over redshifts. Small: the cosmology derivative does
  not depend on where we are in IGM space.
- centre: the derivative at mpg_central, and its distance from the hypercube mean in units of the spread.
"""
import argparse
import json

import numpy as np

from common import OUT, arinyo, inputs_for, p1d, snapshots

LOG_INPUTS = ("Delta2_p", "kF_filt_Mpc")
COSMO = ("Delta2_p", "n_p")
IGM = ("mF", "sigT_Mpc", "gamma", "kF_Mpc")
K_SCORE = (1.0, 3.0)
STEP = 0.02


def to_u(name, v):
    return np.log(v) if name in LOG_INPUTS else v


def from_u(name, u):
    return np.exp(u) if name in LOG_INPUTS else u


def derivatives(label):
    from forestflow.emulator.loading import load_emulator
    S = snapshots()
    emu = load_emulator(label)
    idx = np.arange(len(S["z"]))
    base = inputs_for(S, idx, emu)
    hyper = np.array([s.startswith("mpg_") and s[4:].isdigit() for s in S["sim"]])
    sd = {n: float(np.std(to_u(n, base[n][hyper]))) for n in emu.input_labels}
    lnp0 = np.log(p1d(S, idx, arinyo(emu, base)))
    D = {}
    for n in emu.input_labels:
        h = STEP * sd[n]
        out = []
        for sgn in (+1, -1):
            inp = dict(base)
            inp[n] = from_u(n, to_u(n, base[n]) + sgn * h)
            scale = inp[n] / base[n] if n == "Delta2_p" else None
            out.append(np.log(p1d(S, idx, arinyo(emu, inp), linear_scale=scale)))
        D[n] = (out[0] - out[1]) / (2 * STEP)  # per training sd
        print(f"  {label}: {n} done", flush=True)
    return S, emu, D, lnp0, sd, hyper


def scores(S, emu, D, hyper):
    k = S["k"]
    ik = [int(np.argmin(abs(k - kk))) for kk in K_SCORE]
    zs = np.unique(S["z"][hyper])
    res = {"spread": {}, "igm_r2": {}, "centre_offset": {}}
    cen = S["sim"] == "mpg_central"
    for n, d in D.items():
        res["spread"][n], res["centre_offset"][n] = {}, {}
        for kk, j in zip(K_SCORE, ik):
            sp, off = [], []
            for z in zs:
                m = hyper & np.isclose(S["z"], z)
                v = d[m, j]
                sp.append(np.std(v) / np.sqrt(np.mean(v ** 2)))
                c = d[cen & np.isclose(S["z"], z), j]
                if len(c):
                    off.append(abs(c[0] - v.mean()) / max(np.std(v), 1e-12))
            res["spread"][n][f"k{kk:g}"] = float(np.median(sp))
            res["centre_offset"][n][f"k{kk:g}"] = float(np.median(off)) if off else None
        if n in COSMO:
            res["igm_r2"][n] = {}
            for kk, j in zip(K_SCORE, ik):
                r2 = []
                for z in zs:
                    m = hyper & np.isclose(S["z"], z)
                    X = np.column_stack([np.ones(m.sum())] + [S[q][m] for q in IGM])
                    y = d[m, j]
                    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
                    r2.append(1 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2))
                res["igm_r2"][n][f"k{kk:g}"] = float(np.median(r2))
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+")
    a = p.parse_args()
    for label in a.labels:
        S, emu, D, lnp0, sd, hyper = derivatives(label)
        res = {"label": label, "input_sd": sd, **scores(S, emu, D, hyper)}
        d = OUT / label
        d.mkdir(parents=True, exist_ok=True)
        json.dump(res, open(d / "derivatives.json", "w"), indent=1)
        np.savez(d / "derivatives.npz", k=S["k"], z=S["z"], sim=S["sim"], hyper=hyper, lnp0=lnp0,
                 **{f"d_{n}": v for n, v in D.items()})
        print(label)
        for n in D:
            s = res["spread"][n]; c = res["centre_offset"][n]
            r2 = res["igm_r2"].get(n)
            print(f"  {n:12s} spread k1 {s['k1']:.2f} k3 {s['k3']:.2f}  centre offset k1 {c['k1']:.2f} k3 {c['k3']:.2f}"
                  + (f"  IGM R2 k1 {r2['k1']:.2f} k3 {r2['k3']:.2f}" if r2 else ""))


if __name__ == "__main__":
    main()
