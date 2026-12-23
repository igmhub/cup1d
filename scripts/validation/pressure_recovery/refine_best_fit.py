"""Best fits restarted from the best sample of each finished chain, inside the hull and with a much wider hull.

    python scripts/validation/pressure_recovery/refine_best_fit.py CONFIG_NAME [...]

Why: a minimizer that agrees between its starts can still miss the minimum; the chain has explored the whole posterior.
The wide hull (training set enlarged by 50% instead of 5%, same prior box for the IGM parameters) says how much the data gain by
leaving the training range: a large gain means that the fit is held back by the hull. There the emulator extrapolates, so only
the gain is of interest, not the values. Writes $SCRATCH/pressure_recovery/analysis/bestfit__<config>.json (not blinded).
"""
import dataclasses
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

from interior_minimum import HERE, Barrier  # sets the JAX precision first

import jax.numpy as jnp
import numpy as np

from cup1d.configuration import Args
from cup1d.emulator.hull import TrainingDomain
from cup1d.inference import Analysis
from cup1d.numerics.likelihood import build_log_density

S = Path(os.environ["SCRATCH"])


def widened(prepared, domain, margin):
    """The prepared likelihood with the training hull enlarged by another margin (the YAML path only allows 5%)."""
    hulls = TrainingDomain(domain.suite, domain.zs, margin=margin).hull.hulls
    rows, offsets = [], []
    for h in hulls:
        row = np.zeros((len(h.eq), len(domain.params)))
        row[:, [h.dim0, h.dim1]] = h.eq
        rows.append(row)
        offsets.append(h.eq2[:, 0])
    rows, offsets = np.vstack(rows), np.concatenate(offsets)
    if margin == domain.margin:
        assert np.allclose(rows, prepared.hull_matrix) and np.allclose(offsets, prepared.hull_offset)
    return dataclasses.replace(prepared, hull_matrix=jnp.asarray(rows), hull_offset=jnp.asarray(offsets))


def main(name):
    args = Args.from_yaml(HERE / "configs" / f"{name}.yaml", verbose=False, path_out=str(S / "out_DESI_DR1"))
    fitter = Analysis(args, out_folder=args.out_folder, create_output=False).fitter
    folder = Path(args.out_folder) / "chain_1"
    chain, lnprob = np.load(folder / "chain.npy", mmap_mode="r"), np.load(folder / "lnprob.npy")
    assert lnprob.shape == chain.shape[:2], (lnprob.shape, chain.shape)
    old = min(json.loads((folder / "interior.json").read_text())["runs"], key=lambda r: r["value"])
    out = {"chain_best": float(-2 * np.nanmax(lnprob)), "old": old["value"], "names": list(fitter.like.free_param_names)}
    compiled, offsets = fitter.compiled_residuals, fitter.like.blind or {}
    domain = fitter.like.theory.training_domain
    # the best sample of the chain and the best one of each half of the walkers
    halves = [np.array(chain[:, w][np.unravel_index(np.nanargmax(lnprob[:, w]), lnprob[:, w].shape)], float)
              for w in (slice(0, 128), slice(128, 256))]
    starts = [*halves, np.array(old["cube"])]
    for label, margin in (("hull", 0.05), ("wide", 0.5)):
        prepared = widened(compiled.prepared, domain, margin)
        barrier = Barrier(SimpleNamespace(prepared=prepared, backend=compiled.backend))
        evaluate, to_physical = build_log_density(prepared, compiled.backend)
        # weak wall from the start: a strong one pushes the point out of its basin (D, DR1+hires: 965.3 instead of < 963)
        found = [barrier.minimize(x, mus=(0.01, 0.001), edge=1e-6)[:2] for x in starts]
        cube, value = min(found, key=lambda f: f[1])
        starts = [cube]
        fitter.set_mle(cube, value, force=True)
        star = fitter.best_fit_star()
        profile = evaluate(to_physical(jnp.asarray(cube)))
        slack = np.asarray(barrier.parts(cube)[1])
        out[label] = {"value": value, "all": [f[1] for f in found], "cube": cube.tolist(),
                      "chi2": float(np.ravel(profile["chi2_profile"])[0]), "min_slack": float(slack.min()),
                      "star": [float(star[n]) - float(offsets.get(n, 0.0)) for n in ("Delta2_star", "n_star")]}
        (S / "pressure_recovery" / "analysis" / f"bestfit__{name}.json").write_text(json.dumps(out))
    print(name, "chain best", round(out["chain_best"], 2), "old", round(out["old"], 2),
          {k: (np.round(out[k]["all"], 2).tolist(), round(out[k]["chi2"], 2)) for k in ("hull", "wide")}, flush=True)


if __name__ == "__main__":
    for item in sys.argv[1:]:
        main(item)
