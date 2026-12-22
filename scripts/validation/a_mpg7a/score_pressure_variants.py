"""Score ForestFlow P1D residuals in the DR1+HIRES measurement covariance."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.linalg import block_diag, cho_factor, cho_solve

from cup1d import Args
from cup1d.likelihood.likelihood import emulator_interpolation_weights
from cup1d.p1ds.factory import set_p1d
from cup1d.utils.rebinning import Rebinning
from lace.cosmo.cosmology import Cosmology

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("config", type=Path)
parser.add_argument("results", nargs="+", type=Path)
parser.add_argument("--json", type=Path)
parser.add_argument("--reference", choices=("fit", "sim"), default="fit")
args = parser.parse_args()
a = Args.from_yaml(args.config,verbose=False)
data = {key:set_p1d(a,key) for key in a.data_label}
c = Cosmology(cosmo_label=a.fid_cosmo_label)
binning = Rebinning(data,k_rebin_factor=a.k_rebin_factor,n_k_emu=a.n_k_emu,
                    shared_k_grid=a.shared_k_grid,k_rebin_margin=a.k_rebin_margin)
blocks=[]
for key,d in data.items():
    f=(a.cov_factor_by_dataset or {}).get(key,{}).get("val_stat",1)
    blocks.append(d.full_cov_P1D_kms+(f*f-1)*d.full_cov_stat_P1D_kms)
factor=cho_factor(block_diag(*blocks))
operators={}
conversion={z:c.get_dkms_dMpc(z) for z in set(np.concatenate([d.z for d in data.values()]))}
summary = {}
for path in args.results:
    d=np.load(path)
    labels=d["labels"]
    k=d["k_iMpc"]
    by_sim={}
    for sim in np.unique(labels[:,0]):
        nominal = np.isclose(d["flux_scaling"],1) if "flux_scaling" in d else True
        ids=np.flatnonzero((labels[:,0]==sim)&nominal)
        if not len(ids):
            continue
        z=labels[ids,1].astype(float)
        key = (tuple(z), tuple(k))
        if key not in operators:
            ez,ek=np.repeat(z,len(k)),np.tile(k,len(z))
            proj=[]
            for dataset,obs in data.items():
                for i,(zi,ki) in enumerate(zip(obs.z,binning.k_ikms[dataset])):
                    W=emulator_interpolation_weights(np.full(len(ki),zi),ki*conversion[zi],ez,ek,linear_k=True)
                    proj.append(obs.P1Dsmooth_kms[i][:,None]*(binning._weights(dataset)[i]@W))
            operators[key] = np.vstack(proj)
        r=operators[key] @ d[f"{args.reference}_residual"][ids].ravel()
        by_sim[sim]=float(r@cho_solve(factor,r))
    cube=[v for s,v in by_sim.items() if s.removeprefix("mpg_").isdigit()]
    summary[path.stem] = {str(s):v for s,v in by_sim.items()}
    print(path.stem, "cube median/p90", np.percentile(cube,[50,90]),
          "central & seed", {s:v for s,v in by_sim.items() if s in ("mpg_central","mpg_seed","mpg_reio")},
          "max |target curvature|", np.max(abs(d["curvature"])) if "curvature" in d else "unavailable")

if args.json:
    args.json.write_text(json.dumps(summary, indent=2)+"\n")
