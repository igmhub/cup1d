"""Does the second blob survive another emulator? Profile chi2 at forest_mpg_gp DR1+hires posterior samples.

    python scripts/validation/emulator_eval/blob_profile.py <label> [<label> ...] [--n-per-blob 8]

Samples of the forest_mpg_gp DR1+hires chain (``forest_mpg_gp/chain_4``, current baseline), half from the main blob
and half from the second (gamma_1 cube < 0.45, lessons_learned 2026-12-19). At each sample the cosmology (As, ns,
hence Delta2_star and n_star) is held fixed and every other parameter is re-minimized (least squares on the JAX
whitened residuals, starting from the sample) with forest_mpg_gp and with each emulator, all with forest_mpg_gp's
emulator covariance (``emu_cov_label``): chi2_prof(cosmology) per emulator. If the second blob is an emulator
artefact, its profile chi2 rises relative to the main blob for the new emulator. (Plain importance reweighting with
the nuisances frozen fails: Delta chi2 ~ +40-60 everywhere, the weights collapse onto one sample.)

Parameters missing from the chain (forest_mpg7a: kF_filt_kms_i) start at the kF_kms_i factor. Configurations: the
pipeline's ($SCRATCH/emulator_eval/<label>/configs/data_covgp.yaml; forest_mpg_gp: data.yaml). Writes
$SCRATCH/emulator_eval/blob_profile.{json,png} (all emulators of the run) and
<label>/blob_profile.{json,png} (forest_mpg_gp and that label).
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("/pscratch/sd/j/jjchaves/emulator_eval")
CHAIN = "/pscratch/sd/j/jjchaves/out_DESI_DR1/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_4"
LOW_GAMMA_CUBE = 0.45
COSMO = ("As", "ns")


def fitter_for(config):
    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    args = Args.from_yaml(config, verbose=False, path_out=str(OUT / "check"))
    f = Analysis(args, out_folder=None).fitter
    if getattr(f, "compiled_residuals", None) is None:
        from cup1d.numerics.minimize import CompiledResiduals
        f.compiled_residuals = CompiledResiduals(f.like)
    return f


def profile(fitter, values):
    """Cosmology fixed, the rest re-minimized from ``values`` (physical, by name): chi2 and the best cube."""
    from scipy.optimize import least_squares

    names = list(fitter.like.free_params)
    start = np.array([fitter.value_in_cube(n, values[n] if n in values else values[n.replace("kF_filt_kms", "kF_kms")])
                      for n in names])
    start = np.clip(start, 1e-6, 1 - 1e-6)
    free = np.array([i for i, n in enumerate(names) if n not in COSMO])
    cr = fitter.compiled_residuals
    r0 = cr.residuals(start)
    if r0 is None:  # start outside the hull: move the IGM towards the prior centre until admitted
        start = fitter.admissible_start(start)
        r0 = cr.residuals(start)
    wall = np.full(cr.n_residuals, 1e3)
    fun = lambda x: (lambda r: wall if r is None else r)(cr.residuals(x, base=start, index=free))
    jac = lambda x: cr.jacobian(x, base=start, index=free)
    sol = least_squares(fun, start[free], jac=jac, bounds=(0.0, 1.0), method="trf", x_scale="jac", max_nfev=200)
    best = start.copy()
    best[free] = sol.x
    return float(fitter.get_chi2(best)), best


def main():
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+")
    p.add_argument("--n-per-blob", type=int, default=8)
    p.add_argument("--seed", type=int, default=2)
    a = p.parse_args()
    chain = Path(CHAIN)
    res = np.load(chain / "sampler_results.npy", allow_pickle=True).item()
    names = list(res["parameter_names"])
    cube = np.asarray(np.load(chain / "chain.npy", mmap_mode="r")).reshape(-1, len(names))
    der = np.load(chain / "derived.npz")
    D, nst = np.asarray(der["Delta2_star"]).reshape(-1), np.asarray(der["n_star"]).reshape(-1)
    low = cube[:, names.index("gamma_1")] < LOW_GAMMA_CUBE
    rng = np.random.default_rng(a.seed)
    idx = np.r_[rng.choice(np.flatnonzero(~low), a.n_per_blob, replace=False),
                rng.choice(np.flatnonzero(low), a.n_per_blob, replace=False)]
    blob = np.r_[np.zeros(a.n_per_blob, int), np.ones(a.n_per_blob, int)]

    ref = fitter_for(OUT / "forest_mpg_gp/configs/data.yaml")
    values = [{n: ref.value_from_cube(n, c) for n, c in zip(names, cube[i])} for i in idx]
    result = {"chain": str(chain), "samples": idx.tolist(), "blob": blob.tolist(),
              "Delta2_star": D[idx].tolist(), "n_star": nst[idx].tolist(), "chi2": {}}
    for label in ["forest_mpg_gp", *a.labels]:
        f = ref if label == "forest_mpg_gp" else fitter_for(OUT / label / "configs/data_covgp.yaml")
        chi = []
        for j, v in enumerate(values):
            c, _ = profile(f, v)
            chi.append(c)
            print(f"{label:14s} sample {idx[j]:7d} blob {blob[j]} Delta2_star {D[idx[j]]:.3f}: profile chi2 {c:.2f}", flush=True)
        chi = np.array(chi)
        result["chi2"][label] = chi.tolist()
        print(f"{label}: min profile chi2 main {chi[blob == 0].min():.2f}, second {chi[blob == 1].min():.2f}, "
              f"difference (second - main) {chi[blob == 1].min() - chi[blob == 0].min():+.2f}", flush=True)
    json.dump(result, open(OUT / "blob_profile.json", "w"), indent=1)
    plot(result, OUT / "blob_profile.png")
    for label in a.labels:  # per label (the pipeline's report reads these): forest_mpg_gp and the label
        one = dict(result, chi2={k: result["chi2"][k] for k in ("forest_mpg_gp", label)})
        (OUT / label).mkdir(parents=True, exist_ok=True)
        json.dump(one, open(OUT / label / "blob_profile.json", "w"), indent=1)
        plot(one, OUT / label / "blob_profile.png")


def plot(result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    D, blob = np.array(result["Delta2_star"]), np.array(result["blob"])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for i, (label, chi) in enumerate(result["chi2"].items()):
        chi = np.array(chi)
        rel = chi - chi[blob == 0].min()
        for b, m in ((0, "o"), (1, "s")):
            ax.scatter(D[blob == b], rel[blob == b], marker=m, color=f"C{i}",
                       label=f"{label} ({'main' if b == 0 else 'second'} blob)")
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel(r"$\Delta^2_\star$ of the forest_mpg_gp sample (blinded)")
    ax.set_ylabel(r"profile $\chi^2$ - min over main-blob samples")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("wrote", path)


if __name__ == "__main__":
    main()
