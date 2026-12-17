"""Checks of the synthetic-data covariance scaling (mock_cov_scaling) and the uncut-grid spline (emu_cov_p1d).

    python scripts/validation/setup_time/synthetic_cov_spline_check.py config.yaml [seed]

1. sqrt of the diagonal of the scaled covariance over the measurement's, per data set and z;
2. kept data vector identical with emu_cov_p1d lya and spline (same noise realization);
3. spline of the noisy synthetic P1D against the noiseless one at the kept points: uncut grid
   (data procedure) and kept scales only, rms and worst relative error by k position in the z bin.
"""
import sys

import numpy as np

from cup1d import Analysis, Args
from cup1d.p1ds.smooth_p1d import smooth_lists

config = sys.argv[1]
seeds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1]
out = "/pscratch/sd/j/jjchaves/setup_profile/emu_scale"


def build(scaling, mode, noise, seed=1):
    args = Args.from_yaml(config, verbose=False)
    args.mock_cov_scaling, args.emu_cov_p1d, args.add_noise, args.seed_noise = scaling, mode, noise, seed
    args.numerical_backend = "numpy"
    return Analysis(args, out_folder=out, create_output=False).fitter.like.data


base = build("none", "lya", False)
scaled = build("signal", "lya", False)
print("1. sqrt(diag scaled cov / diag measurement cov), per z (median over k [min, max])")
for key in base:
    d0, d1 = base[key], scaled[key]
    rows = []
    for iz, z in enumerate(d0.z):
        r = np.sqrt(np.diag(d1.cov_P1D_kms[iz]) / np.diag(d0.cov_P1D_kms[iz]))
        rows.append(f"z={z:.1f} {np.median(r):.3f} [{r.min():.3f},{r.max():.3f}]")
    print(f"  {key}: " + "; ".join(rows))

acc = {}
for seed in seeds:
    lya = build("signal", "lya", True, seed)
    spl = build("signal", "spline", True, seed)
    print(f"2. seed {seed}: kept data identical in both modes:",
          all(np.array_equal(lya[k].full_P1D_kms, spl[k].full_P1D_kms) for k in lya), flush=True)
    for key in spl:
        d, ref = spl[key], scaled[key].full_P1D_kms
        uncut = np.concatenate(d.P1Dsmooth_kms)
        kept_only = np.concatenate(smooth_lists(d.z, d.k_ikms, d.P1D_kms, [np.diag(c) for c in d.cov_P1D_kms]))
        lo = np.concatenate([np.arange(len(k)) < 3 for k in d.k_ikms])
        hi = np.concatenate([np.arange(len(k)) >= len(k) - 3 for k in d.k_ikms])
        for name, sm in (("uncut", uncut), ("kept only", kept_only)):
            e = sm / ref - 1
            acc.setdefault((key, name), []).append((np.sqrt(np.mean(e**2)), np.sqrt(np.mean(e[lo]**2)),
                                                    np.sqrt(np.mean(e[hi]**2)), np.sqrt(np.mean(e[~lo & ~hi]**2))))
        acc.setdefault((key, "rows"), (len(d.spline_rows["z"]), int(d.spline_rows["kept"].sum())))
print(f"3. spline / noiseless - 1 at the kept points, rms over {len(seeds)} seeds: all, 3 lowest-k, 3 highest-k, interior bins of each z")
for (key, name), v in acc.items():
    if name == "rows":
        print(f"  {key}: spline over {v[0]} rows ({v[1]} kept)")
        continue
    m = np.sqrt(np.mean(np.square(v), axis=0))
    print(f"  {key} {name:9s}: all {m[0]:.4f}  low-k {m[1]:.4f}  high-k {m[2]:.4f}  interior {m[3]:.4f}")
