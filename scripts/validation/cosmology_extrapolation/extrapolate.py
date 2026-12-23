"""How much do the pressure emulators depend on Delta2_p and n_p, and can they extrapolate in them?

    JAX_PLATFORMS=cpu python scripts/validation/cosmology_extrapolation/extrapolate.py [ratio u0 kfilt]

P1D = Arinyo model(coefficients, linear power). The linear power is exact for any cosmology: only the dependence of the
Arinyo coefficients on Delta2_p and n_p is emulated. Hyperparameters are those of each bundle; the GP is refitted
without the boxes under test. Errors are against the P1D of the Arinyo coefficients the emulator was trained on.
"""
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "emulator_eval"))
from common import FF, snapshots  # noqa: E402
from forestflow.emulator.arinyo_gp7 import matern52  # noqa: E402
from forestflow.fitting.jax_fitter import FitGeometry, _as_dict, model_one  # noqa: E402

jax.config.update("jax_enable_x64", True)
S = snapshots()
GEO = FitGeometry(**S["geometry"].item())
G, K = _as_dict(GEO, jnp), S["k"]
BANDS = ((0.09, 1), (1, 3), (3, 5.5))
_p1d = jax.jit(jax.vmap(lambda a, l3, l1, f: model_one(G, a, l3, l1, f, xp=jnp)[1]))
KP = 0.7


def rms(v):
    return " ".join(f"{100 * np.sqrt(np.mean(v[..., (K >= a) & (K < b)] ** 2)):5.2f}" for a, b in BANDS)


class GP:
    """Bundle GP that can be refitted on a subset of the boxes."""

    def __init__(self, name):
        d = np.load(FF / f"data/gp_emulators/forest_mpg7p_{name}.npz")
        self.d, self.x, self.ell, self.noise = d, d["X_train"], d["length_scale"], float(d["noise2"])
        self.rbf = str(d["kernel"]) == "rbf"
        self.y = self.kernel(self.x, self.x) @ d["weights"] + self.noise * d["weights"] + d["intercept"]
        phys = self.x[:, :5] * d["input_std"][:5] + d["input_mean"][:5]
        phys[:, 0] = np.exp(phys[:, 0])
        # rows of the snapshots at the original mean flux, and the box of every row
        hyper = np.flatnonzero([s[4:].isdigit() for s in S["sim"]])
        self.box, self.row = np.empty(len(phys), object), np.full(len(phys), -1)
        for i in hyper:
            same = np.isclose(phys[:, 0], S["Delta2_p"][i], rtol=1e-6) & np.isclose(phys[:, 1], S["n_p"][i], rtol=1e-8) \
                & np.isclose(phys[:, 3], S["sigT_Mpc"][i], rtol=1e-6)
            self.box[same] = S["sim"][i]
            self.row[same & np.isclose(phys[:, 2], S["mF"][i], rtol=1e-6)] = i
        assert all(b is not None for b in self.box) and (self.row >= 0).sum() == 330
        self.nominal = np.flatnonzero(self.row >= 0)

    def kernel(self, a, b):
        if not self.rbf:
            return matern52(a, b, self.ell)
        a, b = a / self.ell, b / self.ell
        return np.exp(-0.5 * np.maximum((a ** 2).sum(1)[:, None] + (b ** 2).sum(1)[None] - 2 * a @ b.T, 0))

    def fit(self, keep, drop_inputs=()):
        """Predictor (standardized inputs -> physical coefficients) from the rows ``keep``."""
        use = np.ones(self.x.shape[1])
        use[list(drop_inputs)] = 0
        xt = self.x[keep] * use
        c = cho_factor(self.kernel(xt, xt) + self.noise * np.eye(len(xt)), lower=True)
        one = cho_solve(c, np.ones(len(xt)))
        mean = one @ self.y[keep] / one.sum()
        w = cho_solve(c, self.y[keep] - mean)
        return lambda x: self.physical(self.kernel(x * use, xt) @ w + mean)

    def physical(self, y):
        a = y * self.d["output_std"] + self.d["output_mean"]
        a[:, 0], a[:, 4] = -np.exp(a[:, 0]), np.exp(a[:, 4])
        return a

    def p1d(self, coefficients, rows, dlnD=0.0, dn=0.0):
        i = self.row[rows]
        t = [np.exp(dlnD) * (np.asarray(k) / KP) ** dn for k in (GEO.k3, GEO.k1)]
        return np.asarray(_p1d(jnp.asarray(coefficients), S["linP3"][i] * t[0], S["linP1"][i] * t[1], S["fz"][i]))


for name in sys.argv[1:] or ("ratio", "u0", "kfilt"):
    gp = GP(name)
    nom, everything = gp.nominal, np.ones(len(gp.x), bool)
    truth, full = gp.p1d(gp.physical(gp.y[nom]), nom), gp.fit(everything)
    error = lambda predict, rows: gp.p1d(predict(gp.x[rows]), rows) / truth[np.searchsorted(nom, rows)] - 1
    sd = gp.d["input_std"]
    print(f"\n=== {name}   (columns: k {BANDS})   sd of ln Delta2_p {sd[0]:.3f}, n_p {sd[1]:.4f}")

    # 1. sizes: response of ln P1D to a fixed step, split in linear power (exact) and coefficients (emulated)
    for j, label, step in ((1, "n_p", 0.05), (0, "ln Delta2_p", 0.2)):
        def response(shift, half=0.02):
            """d ln P1D for ``step``, slope measured at inputs displaced by ``shift``: linear part, emulated part."""
            up, dn, mid = (gp.x[nom].copy() for _ in range(3))
            mid[:, j] += shift / sd[j]; up[:, j] += (shift + half * step) / sd[j]; dn[:, j] += (shift - half * step) / sd[j]
            kw = {"dn" if j else "dlnD": shift}
            plus, minus = ({"dn" if j else "dlnD": shift + s * half * step} for s in (1, -1))
            a = full(mid)
            lin = np.log(gp.p1d(a, nom, **plus) / gp.p1d(a, nom, **minus)) / (2 * half)
            emu = np.log(gp.p1d(full(up), nom, **kw) / gp.p1d(full(dn), nom, **kw)) / (2 * half)
            return lin, emu
        lin, emu = response(0.0)
        print(f"response of P1D [%] to a step {step} in {label}: linear power {rms(lin)} | coefficients {rms(emu)} | "
              f"sum {rms(lin + emu)} | box-to-box spread of coefficients part {rms(emu - emu.mean(0))}")
        for shift in ((-0.05, -0.10) if j else (-0.3, 0.3)):
            print(f"   slope of the coefficients part moved by {shift:+.2f}: change {rms(response(shift)[1] - emu)}")

    # 2. can it extrapolate? leave out the 6 boxes at one end, against leaving out one box at a time
    boxes = np.array(sorted(set(gp.box)))
    at3 = {b: np.flatnonzero((S["sim"] == b) & np.isclose(S["z"], 3))[0] for b in boxes}
    single = np.concatenate([error(gp.fit(gp.box != b), nom[gp.box[nom] == b])[None] for b in boxes])
    print(f"leave one box out, all boxes: {rms(single)}")
    for j, label in ((1, "n_p"), (0, "Delta2_p")):
        value = np.array([S[label][at3[b]] for b in boxes])
        order = np.argsort(value)
        for where, idx in (("lowest", order[:6]), ("middle", order[12:18]), ("highest", order[-6:])):
            out, rest = boxes[idx], np.delete(value, idx)
            rows = nom[np.isin(gp.box[nom], out)]
            predict = gp.fit(~np.isin(gp.box, out))
            e = error(predict, rows).reshape(6, 11, -1)
            s = single[np.sort(idx)]
            gap = max(rest.min() - value[idx].min(), value[idx].max() - rest.max(), 0)
            no = error(gp.fit(~np.isin(gp.box, out), (j,)), rows)
            print(f"6 boxes with {where:7s} {label:8s} out: error {rms(e)} | same boxes one at a time {rms(s)} | "
                  f"mean error {' '.join(f'{100 * e[..., (K >= a) & (K < b)].mean():+5.2f}' for a, b in BANDS)} | "
                  f"without the input {rms(no)} | reach outside {gap:.3f}")

    # 3. is the input needed at all?
    for drop, label in (((1,), "n_p"), ((0,), "Delta2_p"), ((0, 1), "both")):
        e = np.concatenate([error(gp.fit(gp.box != b, drop), nom[gp.box[nom] == b])[None] for b in boxes])
        print(f"leave one box out without the input {label}: {rms(e)}  (same hyperparameters)")
