"""Cosmic-variance covariance of the ACCEL2 frontier mocks (2026-12-10).

The frontier mocks reuse the ACCEL2 l160 records (only the P1D is replaced, make_frontier_mocks.py), so
cv_covariance.py would give them the 160 Mpc/h box. The CV covariance of a data bin scales as 1/L^3 (1/L^2 from
the transverse modes, 1/L from the line-of-sight modes per bin), so a box of side L gets the relative covariance
of ACCEL2 (mocks_v3/cv_dr1cont/accel2) times (160/L)^3, times the outer product of its own mock P1D (the P3D
change with resolution is neglected). l160_r25 is the ACCEL2 run itself (factor 1).

With a third argument, the relative covariance is that file's (cv_covariance.py --p1d_file <box>.npz, computed on
the box's own mode grid) and no L scaling is applied: used for l320_r50, as the 1/L^3 scaling ignores which modes
fall in which data bin (1-3 per DR1 bin).

Usage: python scripts/validation/accel2_convergence/frontier_cv.py <minimizer_results.npy of the frontier fit> <box> [cv npz]
Writes $SCRATCH/accel2_frontier/cv_<box>_DESIY1_QMLE3__Karacayli2022.npz.
"""
import contextlib, io, os, sys
import numpy as np
from cup1d.inference import Analysis

res, box = sys.argv[1], sys.argv[2]
L = float(box.split("_")[0][1:])
S = os.environ["SCRATCH"]
ref = dict(np.load(sys.argv[3] if len(sys.argv) > 3 else
               f"{S}/mocks_v3/cv_dr1cont/accel2_DESIY1_QMLE3__Karacayli2022.npz", allow_pickle=True))
with contextlib.redirect_stdout(io.StringIO()):
    like = Analysis.from_results(res).like
labels = [str(x) for x in ref["data_labels"]]
mock = np.concatenate([np.asarray(like.data[k].full_P1D_kms, dtype=float) for k in labels])
assert mock.shape == ref["mock"].shape, (mock.shape, ref["mock"].shape)
# (the max |mock / ref mock - 1| printed below compares with the dr1cont accel2 mock, or with the cv_covariance
# mock without contaminants when a third argument is given)
factor = 1.0 if len(sys.argv) > 3 else (160.0 / L) ** 3
out = dict(ref)
out["cov"] = ref["cov_rel"] * np.outer(mock, mock) * factor
out["cov_rel"] = ref["cov_rel"] * factor
out["mock"] = mock
out["L_Mpc"] = ref["L_Mpc"] if len(sys.argv) > 3 else np.array(float(ref["L_Mpc"]) * L / 160.0)
fname = f"{S}/accel2_frontier/cv_{box}_DESIY1_QMLE3__Karacayli2022.npz"
np.savez(fname, **out)
print(f"{box}: factor {factor:.4f}, max |mock / accel2 mock - 1| {np.max(np.abs(mock / ref['mock'] - 1)):.3f}, "
      f"written {fname}")
