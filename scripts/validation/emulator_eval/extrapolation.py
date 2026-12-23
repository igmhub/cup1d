"""Extrapolation test: P1D error of held-out simulations against their distance outside the training hull.

    python scripts/validation/emulator_eval/extrapolation.py <label> [<label> ...]

Hold-out sets (refit with the bundle's own hyperparameters, ForestFlow ``forestflow.emulator.holdout``):
- singles: each hypercube simulation alone (the leave-one-out);
- blocks: for each input (and for ln(kF_filt/kF), the direction across the narrow kF-kF_filt band), the 3
  simulations with the lowest and the 3 with the highest value at z = 3, held out together: their snapshots lie
  well outside the hull of the rest, which is what a posterior beyond the training set sees.
forest_mpg_gp (sklearn) is not refitted: singles only, from its l1O covariance file.

Distance of a held-out snapshot: the largest, over every 2D projection of the emulator inputs (the projections of
cup1d's hull check), of the signed distance to the convex hull of the kept training rows (all mean-flux
rescalings), each input in units of its training standard deviation (Delta2_p and kF_filt in ln). 0 inside.
Error: rms of the relative P1D error against the joint Arinyo fit (original mean flux), k 1-3 and 3-5.5 /Mpc.

Writes $SCRATCH/emulator_eval/<label>/extrapolation.{json,npz}: per snapshot (set, sim, z, distance, errors) and
the median error in distance bins, the quantity that sets how far the hull can be widened, or how fast a
penalty for leaving it must grow (never as a parameter-dependent covariance: see lessons_learned).
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("/pscratch/sd/j/jjchaves/emulator_eval")
BINS = [0.0, 1e-9, 0.25, 0.5, 1.0, 2.0, np.inf]
BIN_LABELS = ["inside", "0-0.25", "0.25-0.5", "0.5-1", "1-2", ">2"]
BANDS = {"k 1-3": (1.0, 3.0), "k 3-5.5": (3.0, 5.5)}
LOG = ("Delta2_p", "kF_filt_Mpc")


def coords(phys, labels):
    return np.column_stack([np.log(phys[:, i]) if n in LOG else phys[:, i] for i, n in enumerate(labels)])


def distance_outside(train_pts, test_pts, scale):
    """Max over 2D projections of the signed distance to the projected hull of ``train_pts`` (0 when inside)."""
    from scipy.spatial import ConvexHull

    a, b = train_pts / scale, test_pts / scale
    d = np.zeros(len(b))
    for i in range(a.shape[1]):
        for j in range(i):
            eq = ConvexHull(a[:, [i, j]]).equations  # unit normals: n.x + c <= 0 inside
            d = np.maximum(d, np.max(b[:, [i, j]] @ eq[:, :2].T + eq[:, 2], axis=1))
    return np.maximum(d, 0.0)


def hold_out_sets(rows, labels, phys_all):
    hcs = sorted({s for s in rows.sims if s[4:].isdigit()}, key=lambda s: int(s[4:]))
    at3 = {s: np.flatnonzero((rows.sims == s) & (rows.resc == 0))[np.argmin(abs(rows.z[(rows.sims == s) & (rows.resc == 0)] - 3))]
           for s in hcs}
    sets = [(f"single {s}", [s]) for s in hcs]
    full = rows.phys_by_filtering["own"]
    cols = {n: full[:, i] for i, n in enumerate(("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc", "kF_filt_Mpc"))}
    cols["ln(kF_filt/kF)"] = np.log(cols["kF_filt_Mpc"] / cols["kF_Mpc"])
    for n in [*labels, "ln(kF_filt/kF)"]:
        if n == "ln(kF_filt/kF)" and "kF_filt_Mpc" not in labels:
            continue
        order = sorted(hcs, key=lambda s: cols[n][at3[s]])
        sets += [(f"3 lowest {n}", order[:3]), (f"3 highest {n}", order[-3:])]
    return sets


def run(label, rows):
    from forestflow.emulator.loading import load_emulator
    from forestflow.emulator.holdout import refit

    out = {"set": [], "sim": [], "z": [], "distance": [], **{b: [] for b in BANDS}}
    k = rows.k
    sel = {b: (k >= lo) & (k < hi) for b, (lo, hi) in BANDS.items()}
    if label == "forest_mpg_gp":
        labels = ("Delta2_p", "n_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
        phys = rows.phys_by_filtering["common"][:, :6]
        import forestflow
        cov = np.load(Path(forestflow.__path__[0]).parent / "data/covariance/l1O_cov_forest_mpg_gp.npy", allow_pickle=True).item()
        kc, zz = np.asarray(cov.get("k_iMpc", cov.get("k_Mpc"))), np.asarray(cov["zz"])
        selc = {b: (kc >= lo) & (kc < hi) for b, (lo, hi) in BANDS.items()}
        hcs = sorted({s for s in rows.sims if s[4:].isdigit()}, key=lambda s: int(s[4:]))
        pts = coords(phys, labels)
        scale = pts[rows.train].std(0)
        for ig, s in enumerate(hcs):
            keep = rows.train & (rows.sims != s)
            held = np.flatnonzero((rows.sims == s) & (rows.resc == 0))
            d = distance_outside(pts[keep], pts[held], scale)
            for j, h in enumerate(held):
                iz = int(np.argmin(abs(zz - rows.z[h])))
                if not cov["mask"][ig, iz]:
                    continue
                r = cov["rel_diff"][ig, iz]
                out["set"].append(f"single {s}"); out["sim"].append(s); out["z"].append(rows.z[h]); out["distance"].append(d[j])
                for b in BANDS:
                    out[b].append(100 * np.sqrt(np.mean(r[selc[b]] ** 2)))
    else:
        emu = load_emulator(label)
        labels = tuple(emu.input_labels)
        phys = rows.phys(emu)
        pts = coords(phys, labels)
        scale = pts[rows.train].std(0)
        for name, held_sims in hold_out_sets(rows, labels, phys):
            keep = rows.train & ~np.isin(rows.sims, held_sims)
            held = np.flatnonzero(np.isin(rows.sims, held_sims) & (rows.resc == 0))
            e = refit(emu, rows, keep)
            rel = rows.p1d_error(e, held)
            d = distance_outside(pts[keep], pts[held], scale)
            for j, h in enumerate(held):
                out["set"].append(name); out["sim"].append(rows.sims[h]); out["z"].append(rows.z[h]); out["distance"].append(d[j])
                for b in BANDS:
                    out[b].append(100 * np.sqrt(np.mean(rel[j, sel[b]] ** 2)))
            print(f"  {label} {name:28s} median distance {np.median(d):.2f}, rms error k 1-3 "
                  f"{100 * np.sqrt(np.mean(rel[:, sel['k 1-3']] ** 2)):.2f}%", flush=True)
    arr = {kk: np.asarray(v) for kk, v in out.items()}
    summary = {"label": label, "inputs": list(labels), "bins": {}}
    which = np.digitize(arr["distance"], BINS[1:-1], right=False)
    for ib, bl in enumerate(BIN_LABELS):
        m = which == ib
        summary["bins"][bl] = {"n": int(m.sum()), **{b: (float(np.median(arr[b][m])) if m.any() else None) for b in BANDS},
                               **{f"{b} p84": (float(np.percentile(arr[b][m], 84)) if m.any() else None) for b in BANDS}}
    d = OUT / label
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / "extrapolation.npz", **arr)
    json.dump(summary, open(d / "extrapolation.json", "w"), indent=1)
    print(label)
    for bl, v in summary["bins"].items():
        if v["n"]:
            print(f"  distance {bl:9s} n {v['n']:4d}  median k 1-3 {v['k 1-3']:.2f}%  k 3-5.5 {v['k 3-5.5']:.2f}%  "
                  f"(84th {v['k 1-3 p84']:.2f} / {v['k 3-5.5 p84']:.2f})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+")
    a = p.parse_args()
    from forestflow.emulator.holdout import TrainingRows
    rows = TrainingRows(cache=OUT / "training_rows_kfilt.npz")
    for label in a.labels:
        run(label, rows)


if __name__ == "__main__":
    main()
