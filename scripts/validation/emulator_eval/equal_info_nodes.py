"""Redshift nodes at equal steps of the data's cumulative signal-to-noise (2026-12-20).

    python equal_info_nodes.py <config.yaml> [--n 4 5]

SNR^2(z) = P^T C^-1 P of each redshift bin of every dataset in the likelihood (data covariance only), pooled over
datasets. Nodes: z_min and z_max fixed, interior nodes where the cumulative SNR^2 (linear between bin centres)
reaches k/(n-1). Prints the per-bin SNR^2 and the nodes next to geometric and linear ones.
"""

import argparse

import numpy as np

from cup1d.configuration import Args
from cup1d.inference import Analysis

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--n", type=int, nargs="+", default=[4, 5])
a = ap.parse_args()
args = Args.from_yaml(a.config, verbose=False)
an = Analysis(args, out_folder=args.out_folder)
data = an.fitter.like.data
data = data if isinstance(data, dict) else {"data": data}
zs, s2 = [], []
for name, d in data.items():
    if d is None:
        continue
    for iz, z in enumerate(np.atleast_1d(d.z)):
        p = np.asarray(d.get_Pk_iz(iz), float)
        c = np.asarray(d.get_cov_iz(iz), float)
        v = float(p @ np.linalg.solve(c, p))
        print(f"{name:12s} z {z:.2f}  n_k {len(p):3d}  SNR^2 {v:10.1f}")
        zs.append(float(z))
        s2.append(v)
zs, s2 = np.asarray(zs), np.asarray(s2)
zu = np.unique(zs)
tot = np.array([s2[zs == z].sum() for z in zu])
cum = np.concatenate([[0], np.cumsum(0.5 * (tot[1:] + tot[:-1]) * np.diff(zu))])  # trapezoid in z
cum /= cum[-1]
print("\nz, pooled SNR^2, cumulative:")
for z, t, c in zip(zu, tot, cum):
    print(f"  {z:.2f} {t:10.1f} {c:.3f}")
zmin, zmax = 2.2, 4.2
for n in a.n:
    q = np.linspace(0, 1, n)
    eq = np.interp(q, cum, zu)
    eq[0], eq[-1] = zmin, zmax
    print(f"\nn={n}  geometric {np.round(np.geomspace(zmin, zmax, n), 3).tolist()}")
    print(f"n={n}  linear    {np.round(np.linspace(zmin, zmax, n), 3).tolist()}")
    print(f"n={n}  equal-info {np.round(eq, 3).tolist()}")
