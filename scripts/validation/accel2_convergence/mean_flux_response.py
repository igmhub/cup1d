"""Response of P1D to the mean flux, d ln P1D / d ln F̄ (k in 1/Mpc, z), at fixed thermal state.

Three estimates:
- ``mpg``: mpg_central tau rescalings (0.90, 0.95, 1, 1.05, 1.10), phases and axes averaged;
  quadratic fit of ln P in x = ln(F̄ / F̄_0) at each k, slope a and curvature b at x = 0.
- ``nyx``: nyx_central native (#0) vs ``rescale_Fbar_fiducial`` (#1), same thermal state;
  finite difference (one point, so no curvature).
- ``forestflow``: forest_mpg_gp at the mpg_central inputs (rescaling 0), F̄ × (0.9 ... 1.1),
  quadratic fit as for mpg.
Run once to write ``mean_flux_response.npz``; ``response(k, z, x, source)`` evaluates
exp(a x + b x²), the factor that takes P1D from F̄_0 to F̄_0 e^x.
"""
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "mean_flux_response.npz")
K = np.geomspace(0.05, 6.0, 60)  # 1/Mpc


def _avg(entries):
    k = entries[0]["k_iMpc"]
    good = k > 0
    p = np.mean([e["P1D_Mpc"][good] for e in entries], axis=0)
    return k[good], p, np.mean([e["mF"] for e in entries])


def _quad(x, lnp):
    """Per-k quadratic fit lnp[i, :] = c + a x_i + b x_i^2 -> (a, b)."""
    A = np.vstack([np.ones_like(x), x, x ** 2]).T
    coef, *_ = np.linalg.lstsq(A, lnp, rcond=None)
    return coef[1], coef[2]


def build():
    from cup1d.emulator.archive import set_archive
    from lace.archive.nyx_archive import NyxArchive
    from lace.cosmo import cosmology
    from cup1d.emulator.factory import set_emulator
    from cup1d.p1ds.factory import NYX_MOCK_VERSION

    res = {"k": K}
    # --- MPG rescalings
    arch = set_archive(training_set="Cabayol23_fixp3d")
    groups = {}
    for e in arch.data:
        if e["sim_label"] == "mpg_central":
            groups.setdefault(round(float(e["z"]), 2), {}).setdefault(e["ind_rescaling"], []).append(e)
    zs_mpg = sorted(z for z in groups if 2.0 <= z <= 4.6 and len(groups[z]) == 5)
    a_m, b_m = [], []
    for z in zs_mpg:
        rows = [_avg(groups[z][i]) for i in sorted(groups[z])]
        mf0 = _avg(groups[z][0])[2]
        x = np.log(np.array([r[2] for r in rows]) / mf0)
        lnp = np.array([np.interp(np.log(K), np.log(r[0]), np.log(r[1])) for r in rows])
        a, b = _quad(x, lnp)
        a_m.append(a), b_m.append(b)
    res.update(z_mpg=np.array(zs_mpg), a_mpg=np.array(a_m), b_mpg=np.array(b_m))

    # --- ForestFlow at the mpg_central inputs
    emu = set_emulator("forest_mpg_gp")
    cosmo = cosmology.Cosmology(cosmo_params_dict=groups[zs_mpg[0]][0][0]["cosmo_params"])
    zs_ff = [z for z in zs_mpg if emu.zmin <= z <= emu.zmax]
    facs = np.array([0.9, 0.95, 1.0, 1.05, 1.1])
    base = {name: np.array([np.mean([e[name] for e in groups[z][0]]) for z in zs_ff]) for name in emu.emu_params}
    inputs = {name: np.tile(base[name], (len(facs), 1)) for name in emu.emu_params}
    inputs["mF"] = facs[:, None] * base["mF"][None, :]
    kk = np.broadcast_to(K, (len(facs), len(zs_ff), len(K))).copy()
    emu.set_cosmology(cosmo)
    p = emu.p1d_Mpc(np.array(zs_ff), kk, inputs, cosmologies=[cosmo] * len(facs))
    a_f, b_f = [], []
    for iz in range(len(zs_ff)):
        a, b = _quad(np.log(facs), np.log(p[:, iz, :]))
        a_f.append(a), b_f.append(b)
    res.update(z_forestflow=np.array(zs_ff), a_forestflow=np.array(a_f), b_forestflow=np.array(b_f))

    # --- Nyx native vs mean-flux rescaled
    nyx = NyxArchive(nyx_version=NYX_MOCK_VERSION)
    groups = {}
    for e in nyx.data:
        if e["sim_label"] == "nyx_central" and e["ind_rescaling"] in (0, 1):
            groups.setdefault(round(float(e["z"]), 2), {}).setdefault(e["ind_rescaling"], []).append(e)
    zs_n, a_n, dx_n = [], [], []
    for z in sorted(groups):
        if not (2.0 <= z <= 4.6 and len(groups[z]) == 2):
            continue
        (k0, p0, m0), (k1, p1, m1) = _avg(groups[z][0]), _avg(groups[z][1])
        dx = np.log(m1 / m0)
        if abs(dx) < 1e-3:
            continue
        d = np.interp(np.log(K), np.log(k1), np.log(p1)) - np.interp(np.log(K), np.log(k0), np.log(p0))
        zs_n.append(z), a_n.append(d / dx), dx_n.append(dx)
    res.update(z_nyx=np.array(zs_n), a_nyx=np.array(a_n), dx_nyx=np.array(dx_n))
    np.savez(OUT, **res)
    return res


def load():
    return dict(np.load(OUT))


def response(k, z, x, source="mpg"):
    """exp(a x + b x²) at (k [1/Mpc], z): P1D(F̄_0 e^x) / P1D(F̄_0); a, b interpolated in z."""
    r = load()
    zs, a, b = r[f"z_{source}"], r[f"a_{source}"], r.get(f"b_{source}", None)
    def at(arr):
        col = np.array([np.interp(z, zs, arr[:, i]) for i in range(len(r["k"]))])
        return np.interp(np.log(k), np.log(r["k"]), col)
    out = at(a) * x
    if b is not None:
        out = out + at(b) * x ** 2
    return np.exp(out)


if __name__ == "__main__":
    r = build()
    for src in ("mpg", "forestflow", "nyx"):
        zs, a = r[f"z_{src}"], r[f"a_{src}"]
        print(src, "z:", zs)
        for z, row in zip(zs, a):
            print(f"  z={z:.2f} dlnP/dlnF at k=0.1,0.5,1,2,4: " + " ".join(f"{np.interp(np.log(kp), np.log(K), row):+6.2f}" for kp in (0.1, 0.5, 1, 2, 4))
                  + (f"   (dx={r['dx_nyx'][list(zs).index(z)]:+.3f})" if src == "nyx" else ""))
