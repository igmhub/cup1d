"""Project a fractional Arinyo residual covariance into a cup1d extra_cov_file."""
import argparse
from pathlib import Path
import numpy as np
from cup1d import Args
from cup1d.likelihood.likelihood import emulator_interpolation_weights
from cup1d.p1ds.factory import set_p1d
from cup1d.utils.rebinning import Rebinning
from lace.cosmo.cosmology import Cosmology

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
parser.add_argument("residual_covariance", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--term", choices=["cov_raw", "cov_subtracted_psd"], default="cov_raw")
opt = parser.parse_args()
args = Args.from_yaml(opt.config, verbose=False)
src = np.load(opt.residual_covariance)
ez = np.repeat(src["z"], len(src["k_iMpc"]))
ek = np.tile(src["k_iMpc"], len(src["z"]))
cov = src[opt.term]
if not np.isfinite(cov).all() or not np.allclose(cov,cov.T) or np.linalg.eigvalsh(cov).min() < -1e-10:
    raise ValueError("Invalid Arinyo residual covariance")
data = {label:set_p1d(args,label) for label in args.data_label}
for d in data.values():
    if args.exclude_redshifts:
        d.exclude_redshifts(args.exclude_redshifts)
binning = Rebinning(data,k_rebin_factor=args.k_rebin_factor,n_k_emu=args.n_k_emu,
                    shared_k_grid=args.shared_k_grid,k_rebin_margin=args.k_rebin_margin)
cosmo = Cosmology(cosmo_label=args.fid_cosmo_label)
weights = []
for key,d in data.items():
    for index,(z,k) in enumerate(zip(d.z,binning.k_ikms[key])):
        W = emulator_interpolation_weights(np.full(len(k),z),k*cosmo.get_dkms_dMpc(z),ez,ek,linear_k=True)
        smooth = d.P1Dsmooth_kms if d.P1Dsmooth_kms is not None else d.P1D_kms
        weights.append(smooth[index][:,None]*(binning._weights(key)[index]@W))
W=np.vstack(weights)
projected=W@cov@W.T
np.savez_compressed(opt.output,cov=(projected+projected.T)/2,data_labels=list(data),
                    sizes=[len(d.full_zs) for d in data.values()],
                    full_zs=np.concatenate([d.full_zs for d in data.values()]),
                    full_k_ikms=np.concatenate([d.full_k_ikms for d in data.values()]),
                    term=opt.term)
