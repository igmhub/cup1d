"""Reader of the ACCEL2 frontier grid P1D (simulations of several box sizes and resolutions).

Files: ``/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/p1d_from_sim/
l<box, Mpc/h>_r<cell, kpc/h>/plt*_<z>_f<axis>_flux_ps1d.txt``; columns: lower edge of the k
bin (h/Mpc), number of modes, power-weighted k, P1D (h/Mpc, "not normalized"). Used by the
``accel2_resolution`` and ``accel2_boxsize`` notebooks.
"""
import glob
import os

import numpy as np

GRID = "/global/cfs/cdirs/desicollab/users/jjchaves/p1d/accel2/frontier_grid/p1d_from_sim"
HH = 0.675  # ACCEL2 h
SIMS = ["l160_r25", "l160_r50", "l160_r100", "l320_r50", "l320_r100", "l640_r100"]
# data k ranges (1/Mpc): DESI DR1 0.09-3.55, Karacayli 2022 0.38-5.43
K_DESI_MAX, K_HIRES_MAX = 3.55, 5.43


def box_cell(sim):
    """Box (Mpc/h) and nominal cell size (kpc/h) from the label l<box>_r<cell>."""
    box, cell = sim[1:].split("_r")
    return float(box), float(cell)


def load(sim):
    """{z: dict(k (1/Mpc, bin centre), p (Mpc, mean of 3 axes), p_axes (3, nk))}."""
    out = {}
    for path in sorted(glob.glob(os.path.join(GRID, sim, "plt*_fx_flux_ps1d.txt"))):
        z = float(os.path.basename(path).split("_")[1])
        rows = []
        for axis in "xyz":
            dat = np.loadtxt(path.replace("_fx_", f"_f{axis}_"))
            rows.append(dat[:, 3] / HH)
        k = dat[:, 0] * HH
        k = k + 0.5 * (k[1] - k[0])
        p_axes = np.array(rows)
        out[z] = dict(k=k, p=p_axes.mean(axis=0), p_axes=p_axes)
    return out


def log_binned(k, p, edges):
    """Mean of p in bins of k (NaN where a bin has no mode)."""
    idx = np.digitize(k, edges) - 1
    out = np.full(len(edges) - 1, np.nan)
    for i in range(len(edges) - 1):
        sel = idx == i
        if sel.any():
            out[i] = p[sel].mean()
    return out


def ratio(sim_a, sim_b, edges):
    """{z: (k centres, P_a / P_b, scatter of the per-axis ratio / sqrt(3))} on common log bins,
    for the redshifts both simulations have."""
    a, b = load(sim_a), load(sim_b)
    kc = np.sqrt(edges[1:] * edges[:-1])
    out = {}
    for z in sorted(set(a) & set(b)):
        pa = log_binned(a[z]["k"], a[z]["p"], edges)
        pb = log_binned(b[z]["k"], b[z]["p"], edges)
        axes = [log_binned(a[z]["k"], a[z]["p_axes"][i], edges) / log_binned(b[z]["k"], b[z]["p_axes"][i], edges)
                for i in range(3)]
        out[z] = (kc, pa / pb, np.nanstd(axes, axis=0) / np.sqrt(3))
    return out


def match_mean_flux(k, r, z, kfit=(0.1, 0.5), source="mpg"):
    """Mean-flux shift x = ln(F̄_a / F̄_b) that best explains ln(r) on kfit with the P1D
    response of ``mean_flux_response`` (mpg_central rescalings, z clipped to 2.0-4.5);
    returns x and r divided by the response, i.e. P_a / P_b at the mean flux of b."""
    from mean_flux_response import load
    resp = load()
    zs, a, b = resp[f"z_{source}"], resp[f"a_{source}"], resp[f"b_{source}"]
    zc = float(np.clip(z, zs[0], zs[-1]))
    acol = np.interp(np.log(k), np.log(resp["k"]), [np.interp(zc, zs, a[:, i]) for i in range(len(resp["k"]))])
    bcol = np.interp(np.log(k), np.log(resp["k"]), [np.interp(zc, zs, b[:, i]) for i in range(len(resp["k"]))])
    sel = (k > kfit[0]) & (k < kfit[1]) & np.isfinite(r)
    xs = np.linspace(-0.3, 0.3, 6001)
    cost = [np.sum((np.log(r[sel]) - acol[sel] * x - bcol[sel] * x ** 2) ** 2) for x in xs]
    x = xs[int(np.argmin(cost))]
    return x, r / np.exp(acol * x + bcol * x ** 2)
