"""NumPy likelihood against the prepared NumPy and JAX ones, inside and outside the hull, and the hull at the truth.

    python scripts/validation/pressure_recovery/check_backends.py CONFIG
"""
import sys

import numpy as np

import jax

jax.config.update("jax_enable_x64", True)
from cup1d import Analysis, Args
from cup1d.numerics import get_backend
from cup1d.numerics.likelihood import build_log_density, prepare_likelihood

args = Args.from_yaml(sys.argv[1], verbose=False)
args.analytic_marg = {}  # the native likelihood cannot marginalize R_coeff with two correlated data sets: fit it here
like = Analysis(args, create_output=False).like
names = list(like.free_params)
low = np.array([p["min_value"] for p in like.free_params.values()], float)
high = np.array([p["max_value"] for p in like.free_params.values()], float)
theta = np.array([p["value"] for p in like.free_params.values()], float)
rng = np.random.default_rng(1)
points = [theta]
for scale in (0.01, 0.02, 0.03, 0.05, 0.1):
    points += list(np.clip(theta + scale * rng.normal(size=(6, len(theta))) * (high - low), low, high))
points = np.array(points)
out = {}
for name in ("numpy", "jax"):
    backend = get_backend(name)
    out[name] = {k: np.asarray(v) for k, v in build_log_density(prepare_likelihood(like, backend), backend)[0](points).items()
                 if not isinstance(v, dict)}
support = out["numpy"]["support"]
assert np.array_equal(support, out["jax"]["support"])
print("free", len(names), "hull", like.theory.hull_suite, len(like.theory.hull.hulls), "projections; inside", support.sum(), "of", len(points))
inside = np.array([like.theory.training_domain.inside(like.theory.get_emulator_calls(like.Rebin_data.zs[k0], like_params=dict(zip(names, p)))[0])
                   for p in points for k0 in [list(like.Rebin_data.zs)[0]]])
print("native hull check (DESI z only) agrees where JAX accepts:", bool(np.all(inside[support])), inside.sum())
print("max |chi2 jax/numpy - 1|", np.abs(out["jax"]["chi2"][support] / out["numpy"]["chi2"][support] - 1).max(), "chi2 at start", out["jax"]["chi2"][0])
native = np.array([like.get_chi2(dict(zip(names, p))) for p in points[support][:4]])
print("max |chi2 jax/native - 1|", np.abs(out["jax"]["chi2"][support][:4] / native - 1).max(), native)
