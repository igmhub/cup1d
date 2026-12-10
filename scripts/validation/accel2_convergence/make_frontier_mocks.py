"""mock_p1d_file inputs for the ACCEL2 frontier boxes (2026-12-10).

The frontier P1D (accel2_grid.load, 1/Mpc and Mpc) equal the archive ACCEL2_6144_160 P1D for
l160_r25 to 1e-4 at every snapshot, so no normalization is needed. For each box, one npz with the
archive snapshot redshifts (2.0, 2.6, 3.0, 3.6, 4.0, 5.0): a missing z = 3.6 (l160_r50, l160_r100)
is interpolated in ln P between 3.0 and 4.0; the missing z = 5.0 of l640_r100 is l320_r100 at z = 5
times l640_r100 / l320_r100 at z = 4 (box effect <= 0.4%). Used with the ACCEL2 mock config
(`mock_p1d_file`); the IGM recorded in the archive records stays that of l160_r25 (no IGM truth).
Writes $SCRATCH/accel2_frontier/<box>.npz.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import accel2_grid as g

ZS = [2.0, 2.6, 3.0, 3.6, 4.0, 5.0]
OUT = os.path.join(os.environ["SCRATCH"], "accel2_frontier")


def build(sim):
    d = g.load(sim)
    k = d[2.0]["k"]
    P = {z: np.interp(k, d[z]["k"], d[z]["p"]) for z in d}
    if 3.6 not in P:
        w = (3.6 - 3.0) / (4.0 - 3.0)
        P[3.6] = np.exp((1 - w) * np.log(P[3.0]) + w * np.log(P[4.0]))
    if 5.0 not in P:
        ref = g.load("l320_r100")
        P[5.0] = np.interp(k, ref[5.0]["k"], ref[5.0]["p"]) * P[4.0] / np.interp(k, ref[4.0]["k"], ref[4.0]["p"])
    ok = k > 0
    np.savez(f"{OUT}/{sim}.npz", z=np.array(ZS), k_iMpc=k[ok], P1D_Mpc=np.array([P[z][ok] for z in ZS]))
    print(sim, "redshifts in file:", sorted(d), "-> written")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for sim in sys.argv[1:] or ["l160_r25", "l160_r50", "l320_r50", "l320_r100", "l640_r100"]:
        build(sim)
