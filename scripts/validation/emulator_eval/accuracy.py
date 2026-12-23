"""P1D accuracy of a ForestFlow emulator: leave-one-out (30 hypercube simulations), mpg_seed and mpg_reio.

    python scripts/validation/emulator_eval/accuracy.py <label> [<label> ...]

Reference: the P1D of the joint Arinyo fit of each snapshot, not the simulation P1D, whose cosmic variance is not an
emulator error (see forestflow/emulator/covariance.py). Snapshots at their original mean flux.
- l1O: from the emulator's leave-one-out covariance file (``data/covariance/l1O_cov_<label>.npy``: exact refits
  without each hypercube simulation, written by its training script).
- mpg_seed, mpg_reio: the full emulator (neither is in any training set).
- Inputs: archive values; kF_filt_Mpc with the bundle's convention (common.filtering_scale).

Writes $SCRATCH/emulator_eval/<label>/accuracy.json (summary) and accuracy.npz (errors per z and k) for report.py.
"""
import argparse
import json

import numpy as np

from common import FF, OUT, arinyo, inputs_for, p1d, snapshots

K_RANGES = ((0.1, 1.0), (1.0, 3.0), (3.0, 5.5))


def krange_label(lo, hi):
    return f"k {lo:g}-{hi:g}"


def rms(a):
    return float(100 * np.sqrt(np.mean(np.asarray(a) ** 2)))


def evaluate(label):
    from forestflow.emulator.loading import load_emulator
    S = snapshots()
    emu = load_emulator(label)
    res, arrays = {"label": label}, {}
    cov = np.load(FF / f"data/covariance/l1O_cov_{label}.npy", allow_pickle=True).item()
    k = np.asarray(cov.get("k_iMpc", cov.get("k_Mpc")))
    rel, mask = np.asarray(cov["rel_diff"]), np.asarray(cov["mask"])
    res["l1o"] = {}
    for lo, hi in K_RANGES:
        sel = (k >= lo) & (k < hi)
        per = [rms(rel[i][mask[i]][:, sel]) for i in range(len(rel))]
        res["l1o"][krange_label(lo, hi)] = {"median": float(np.median(per)), "p84": float(np.percentile(per, 84)),
                                            "max": float(np.max(per)), "worst_sim": int(np.argmax(per))}
    arrays["l1o_rel"], arrays["l1o_mask"], arrays["l1o_k"], arrays["l1o_z"] = rel, mask, k, np.asarray(cov["zz"])
    ks = S["k"]
    for sim in ("mpg_seed", "mpg_reio"):
        idx = np.flatnonzero(S["sim"] == sim)
        idx = idx[np.argsort(S["z"][idx])]
        r = p1d(S, idx, arinyo(emu, inputs_for(S, idx, emu))) / S["fit"][idx] - 1
        res[sim] = {krange_label(lo, hi): rms(r[:, (ks >= lo) & (ks < hi)]) for lo, hi in K_RANGES}
        res[sim]["worst_z"] = float(S["z"][idx][np.argmax(np.sqrt(np.mean(r[:, (ks >= 1) & (ks < 5.5)] ** 2, axis=1)))])
        arrays[f"{sim}_rel"], arrays[f"{sim}_z"], arrays[f"{sim}_k"] = r, S["z"][idx], ks
    d = OUT / label
    d.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(d / "accuracy.json", "w"), indent=1)
    np.savez(d / "accuracy.npz", **arrays)
    return res


def main():
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+")
    a = p.parse_args()
    for label in a.labels:
        r = evaluate(label)
        line = " | ".join(f"{kr}: {v['median']:.2f}/{v['p84']:.2f}/{v['max']:.2f}" for kr, v in r["l1o"].items())
        print(f"{label}\n  l1O median/84th/max %  {line}")
        for sim in ("mpg_seed", "mpg_reio"):
            print(f"  {sim:9s} rms %  " + " | ".join(f"{krange_label(*x)}: {r[sim][krange_label(*x)]:.2f}" for x in K_RANGES))


if __name__ == "__main__":
    main()
