"""Compare blinded compressed cosmological parameters from completed sampler products."""
import argparse
from pathlib import Path
import numpy as np
from cup1d import Analysis

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("variations", nargs="+", type=Path)
parser.add_argument("--discard", type=int, default=0)
args = parser.parse_args()

def stats(path):
    analysis = Analysis.from_results(path)
    _, _, blobs = analysis.fitter.get_chain(extra_nburn=args.discard)
    names = ("Delta2_star", "n_star")
    if len(blobs) == 0:
        raise ValueError(f"{path}: no retained samples")
    order = blobs.dtype.names or tuple(analysis.fitter.blob_names)
    if any(n not in order for n in names):
        raise ValueError(f"{path}: missing compressed cosmology samples")
    shift = getattr(analysis.like, "blind", None)
    if blobs.dtype.names:
        samples = np.column_stack([blobs[n].ravel() for n in names])
    else:
        samples = blobs[:, [order.index(n) for n in names]]
    return np.mean(samples,axis=0), np.cov(samples,rowvar=False), shift

mean,cov,blind=stats(args.reference)
for path in args.variations:
    test_mean,test_cov,test_blind=stats(path)
    if blind != test_blind:
        raise ValueError(f"{path}: blinding differs from reference")
    diff=test_mean-mean
    print(path, "shift / reference sigma", diff/np.sqrt(np.diag(cov)),
          "joint shift", np.sqrt(diff@np.linalg.solve(cov,diff)),
          "width ratio", np.sqrt(np.diag(test_cov)/np.diag(cov)))
