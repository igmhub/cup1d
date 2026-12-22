"""Write direct-Arinyo marginal bounds from a pushforward of the current mpg7a hull."""
import argparse
import os
from pathlib import Path
import numpy as np
import yaml
import jax
from cup1d import Analysis, Args
from cup1d.numerics import get_backend
from cup1d.numerics.likelihood import prepare_likelihood
from cup1d.numerics.projection import build_derived_model

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("reference", type=Path)
parser.add_argument("direct", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--draws", type=int, default=32768)
parser.add_argument("--seed", type=int, default=1729)
o = parser.parse_args()
jax.config.update("jax_enable_x64", True)
ref = Analysis(Args.from_yaml(o.reference, verbose=False), create_output=False)
if not ref.like.theory.use_hull:
    raise ValueError("Reference must define the emulator input hull")
target = Args.from_yaml(o.direct, verbose=False)
backend = get_backend("jax")
p = prepare_likelihood(ref.like, backend)
derived, z, names = build_derived_model(p.forward, backend)
derive = jax.jit(derived)
rng = np.random.default_rng(o.seed)
samples = []
for start in range(0,o.draws,256):
    u = rng.random((min(256,o.draws-start), len(p.names)))
    theta = np.asarray(p.lower) + u*(np.asarray(p.upper)-np.asarray(p.lower))
    out = derive(theta)
    inputs = np.stack([np.asarray(out["emulator_inputs"][name]) for name in p.hull_params],axis=-1)
    inside = (inputs@np.asarray(p.hull_matrix).T + np.asarray(p.hull_offset) <= p.hull_tol).all(axis=(1,2))
    arr = np.asarray(out["arinyo"])
    good = inside & np.isfinite(arr).all(axis=(1,2))
    samples.append(arr[good])
samples = np.concatenate(samples)
if len(samples) < 100:
    raise ValueError(f"Only {len(samples)} hull-compatible draws. Increase --draws.")
prior,fid = {}, {}
for i,name in enumerate(names):
    section=target.fid_arinyo
    nodes=section[name+"_znodes"]
    values=np.asarray([np.interp(nodes,z,row[:,i]) for row in samples])
    if section[name+"_otype"]=="exp":
        values=np.log(np.abs(values))
    prior[name]=[[float(values.min()),float(values.max())]]
    fid[name]=np.median(values,axis=0).tolist()
o.output.parent.mkdir(parents=True,exist_ok=True)
o.output.write_text(yaml.safe_dump({"base_config":os.path.relpath(o.direct.resolve(),o.output.parent.resolve()),
    "fid_arinyo":{"use_training_priors":False,"flat_priors":prior,"fiducial_values":fid}},sort_keys=False))
np.savez_compressed(o.output.with_suffix(".npz"), arinyo=samples, names=names, z=z, n_trials=o.draws)
print(f"{len(samples)} of {o.draws} draws accepted")
