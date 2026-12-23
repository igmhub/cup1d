"""What the priors and the training hull alone say about Delta2_star and n_star (no data).

    python scripts/validation/pressure_recovery/prior_only.py CONFIG_NAME [--steps 40000]

emcee on the 22 cosmology and IGM parameters with a constant likelihood inside the prior box and the hull; the contaminants do
not enter the hull. NumPy only: the hull inputs are recomputed from the parameters and checked against the finished chain.
For DR1+hires (model_*) the blinding offsets are removed: the hull acts on the true values.
Writes $SCRATCH/pressure_recovery/analysis/prior__<config>.npz: star parameters, the 22 parameters (physical units) and the
hull inputs at every redshift of a subset.
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # never the shared GPU of a login node
import matplotlib

matplotlib.use("Agg")
import emcee
import numpy as np

from cup1d.configuration import Args
from cup1d.emulator.hull import TrainingDomain
from cup1d.inference import Analysis
from cup1d.postprocessing.posterior import histories
from cup1d.postprocessing.posterior.plotter import PosteriorPlotter

HERE, S = Path(__file__).resolve().parent, Path(os.environ["SCRATCH"])
IGM = ("tau_eff", "sigT", "gamma", "kF", "u0")
FROM_KMS = {"sigT_Mpc": "sigT_kms", "kF_Mpc": "kF_kms", "kF_filt_Mpc": "kF_filt_kms"}

parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
parser.add_argument("name")
parser.add_argument("--steps", type=int, default=40000)
a = parser.parse_args()
args = Args.from_yaml(HERE / "configs" / f"{a.name}.yaml", verbose=False, path_out=str(S / "out_DESI_DR1"))
folder = Path(args.out_folder) / "chain_1"
analysis = Analysis.from_results(str(folder / "sampler_results.npy"))
igm = PosteriorPlotter.from_analysis(analysis).igm
result = np.load(folder / "sampler_results.npy", allow_pickle=True).item()
names = list(result["parameter_names"])
index = np.array([i for i, n in enumerate(names) if n in ("As", "ns") or n.startswith(IGM)])
free = [names[i] for i in index]
low, high = np.array([result["parameter_bounds"][n] for n in free]).T
chain, derived = np.load(folder / "chain.npy", mmap_mode="r"), np.load(folder / "derived.npz")
z = derived["z"]
domain = TrainingDomain(analysis.fitter.like.theory.hull_suite, z, margin=0.05)


def design(theta):
    return np.column_stack([np.ones(len(theta)), np.log(theta[:, free.index("As")]), theta[:, free.index("ns")]])


def igm_inputs(theta):
    out = histories.igm_histories(igm, dict(zip(free, theta.T)), z)
    return {n: out[FROM_KMS.get(n, n)] for n in domain.params if n not in ("Delta2_p", "n_p")}


# linear power: a power law in As and ns at fixed transfer function; its coefficients come from the chain itself
some = np.random.default_rng(1).choice(chain.shape[0] * chain.shape[1], 3000, replace=False)
sample = low + (high - low) * np.asarray(chain).reshape(-1, len(names))[some][:, index]
stored = {n: derived[n].reshape((-1,) + derived[n].shape[2:])[some] for n in [*domain.params, "Delta2_star", "n_star"]}
for n, blinded in (("Delta2_p", "Delta2_star"), ("n_p", "n_star"), ("Delta2_star", "Delta2_star"), ("n_star", "n_star")):
    stored[n] = stored[n] - (result["blinding"] or {}).get(blinded, 0.0)
linear = {n: np.linalg.lstsq(design(sample), np.log(stored[n]) if n.startswith("Delta2") else stored[n], rcond=None)[0]
          for n in ("Delta2_p", "n_p", "Delta2_star", "n_star")}
units = {n: np.median(stored[n] / v, axis=0) for n, v in igm_inputs(sample).items()}  # km/s to Mpc; 1 for the others


# every IGM input is linear in its nodes (the mean flux: ln tau_eff), so the sampler uses matrices, not the history code
exact = igm_inputs(sample)
forward = {n: (lambda v: np.log(-np.log(v))) if n == "mF" else (lambda v: v) for n in exact}
backward = {n: (lambda v: np.exp(-np.exp(v))) if n == "mF" else (lambda v: v) for n in exact}
nodes = np.column_stack([np.ones(len(sample)), sample])
matrix = {n: np.linalg.lstsq(nodes, forward[n](v * units[n]), rcond=None)[0] for n, v in exact.items()}


def inputs(theta):
    out = {n: np.exp(design(theta) @ c) if n.startswith("Delta2") else design(theta) @ c for n, c in linear.items()}
    x = np.column_stack([np.ones(len(theta)), theta])
    out.update({n: backward[n](x @ m) for n, m in matrix.items()})
    return out


error = max(np.abs(v / stored[n] - 1).max() for n, v in inputs(sample).items())
print(f"hull inputs reproduce the stored chain within {error:.1e}", flush=True)
assert error < 2e-3


faces, face_offset = [], np.concatenate([h.eq2[:, 0] for h in domain.hull.hulls])
for h in domain.hull.hulls:
    row = np.zeros((len(h.eq), len(domain.params)))
    row[:, [h.dim0, h.dim1]] = h.eq
    faces.append(row)
faces = np.vstack(faces)


def log_prob(x):
    out = inputs(low + (high - low) * np.clip(x, 0, 1))
    points = np.stack([out[n] for n in domain.params], axis=-1)
    ok = np.all((x > 0) & (x < 1), axis=1)
    ok &= np.all(points.reshape(-1, len(domain.params)) @ faces.T + face_offset <= domain.hull.tol, axis=1).reshape(len(x), -1).all(1)
    return np.column_stack([np.where(ok, 0.0, -np.inf), out["Delta2_star"], out["n_star"]])


start = np.array(chain[-1])[:, index]
print("chain samples accepted by this hull:", int(np.isfinite(log_prob(start)[:, 0]).sum()), "of", len(start), flush=True)
sampler = emcee.EnsembleSampler(len(start), len(index), log_prob, vectorize=True,
                                moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.DESnookerMove(), 0.2)])
sampler.run_mcmc(start, a.steps)
burn = a.steps // 4
star = np.asarray(sampler.get_blobs(discard=burn, thin=10, flat=True), float).reshape(-1, 2)
tau = sampler.get_autocorr_time(discard=burn, quiet=True).max()
first, last = np.array_split(star, 2)
theta = low + (high - low) * sampler.get_chain(discard=burn, thin=10, flat=True)
pick = np.random.default_rng(2).choice(len(theta), 60000, replace=False)
few = inputs(theta[pick[:20000]])
np.savez(S / "pressure_recovery" / "analysis" / f"prior__{a.name}.npz", star=star, tau=tau, names=free, low=low, high=high,
         theta=theta[pick], theta_star=star[pick], params=domain.params,
         inputs=np.stack([few[n] for n in domain.params], axis=-1), linear_z=z,
         **{f"linear_{n}": c for n, c in linear.items()})
print(f"{a.name}: prior + hull, no data: Delta2_star {star[:, 0].mean():.4f} +- {star[:, 0].std():.4f}, n_star "
      f"{star[:, 1].mean():.4f} +- {star[:, 1].std():.4f}; steps/tau {(a.steps - burn) / tau:.0f}, halves (sigma) "
      f"{np.round((first.mean(0) - last.mean(0)) / star.std(0), 3)}, acceptance {sampler.acceptance_fraction.mean():.2f}")
