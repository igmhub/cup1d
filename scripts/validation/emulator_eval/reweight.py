"""Does the second blob survive another emulator? chi2 of forest_mpg_gp DR1+hires posterior samples with new emulators.

    python scripts/validation/emulator_eval/reweight.py <label> [<label> ...] [--n 3000] [--chain <chain_N folder>]

Samples of the forest_mpg_gp DR1+hires chain (default ``forest_mpg_gp/chain_4``, the current baseline) are evaluated
with forest_mpg_gp and with each emulator, all with forest_mpg_gp's emulator covariance (``emu_cov_label``), so
Delta chi2 is the emulator alone. Importance weights ``exp(-Delta chi2 / 2)`` reweight the chain: if the second blob
is an emulator artefact, its weight drops. Parameters absent from the chain (forest_mpg7a: kF_filt_kms_i) are set
to the kF_kms_i factor (the kF_filt/kF ratio of mpg_central). The nuisance parameters are not refitted: this shows
the direction of the change, not the new posterior (that needs a chain). Points outside a new emulator's hull have
chi2 = inf (weight 0) and are counted.

Configurations: the pipeline's ($SCRATCH/emulator_eval/<label>/configs/data_covgp.yaml; forest_mpg_gp:
data.yaml; run ``minimizers.py <label>`` once to generate them). Writes $SCRATCH/emulator_eval/<label>/reweight.{json,npz}
and reweight.png (Delta2_star-n_star of the chain, weighted and not, with the DR1 Gaussian).
"""
import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path("/pscratch/sd/j/jjchaves/emulator_eval")
CHAIN = "/pscratch/sd/j/jjchaves/out_DESI_DR1/DESIY1_QMLE3__Karacayli2022/global_opt/forest_mpg_gp/chain_4"
LOW_GAMMA_CUBE = 0.45  # gamma_1 (cube) below: the second blob (lessons_learned 2026-12-19)


def fitter_for(config):
    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    args = Args.from_yaml(config, verbose=False, path_out=str(OUT / "check"))
    return Analysis(args, out_folder=None).fitter


def chi2_all(fitter, values):
    names = list(fitter.like.free_params)
    out = np.empty(len(values))
    for i, v in enumerate(values):
        point = {n: v[n] if n in v else v[n.replace("kF_filt_kms", "kF_kms")] for n in names}
        try:
            out[i] = float(fitter.get_chi2(point))
        except ValueError:
            out[i] = np.inf
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("labels", nargs="+")
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--chain", default=CHAIN)
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    chain = Path(a.chain)
    res = np.load(chain / "sampler_results.npy", allow_pickle=True).item()
    names = list(res["parameter_names"])
    cube = np.asarray(np.load(chain / "chain.npy", mmap_mode="r")).reshape(-1, len(names))
    der = np.load(chain / "derived.npz")
    D, nst = np.asarray(der["Delta2_star"]).reshape(-1), np.asarray(der["n_star"]).reshape(-1)
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(cube), size=min(a.n, len(cube)), replace=False)
    low = cube[idx, names.index("gamma_1")] < LOW_GAMMA_CUBE

    ref = fitter_for(OUT / "forest_mpg_gp/configs/data.yaml")
    values = [{n: ref.value_from_cube(n, c) for n, c in zip(names, cube[i])} for i in idx]
    chi_ref = chi2_all(ref, values)
    print(f"forest_mpg_gp: {len(idx)} samples ({low.mean():.1%} in the second blob), chi2 median {np.median(chi_ref):.1f}")
    for label in a.labels:
        f = fitter_for(OUT / label / "configs/data_covgp.yaml")
        chi = chi2_all(f, values)
        dchi = chi - chi_ref
        ok = np.isfinite(dchi)
        lw = np.where(ok, -0.5 * (dchi - np.min(dchi[ok])), -np.inf)
        w = np.exp(lw)
        w /= w.sum()
        ess = 1.0 / np.sum(w ** 2)
        summary = {
            "label": label, "chain": str(chain), "n": int(len(idx)), "outside_hull": int((~ok).sum()),
            "frac_second_blob_before": float(low.mean()), "frac_second_blob_after": float(w[low].sum()),
            "delta_chi2_median_main": float(np.median(dchi[ok & ~low])),
            "delta_chi2_median_second": float(np.median(dchi[ok & low])) if (ok & low).any() else None,
            "Delta2_star_before": [float(np.mean(D[idx])), float(np.std(D[idx]))],
            "Delta2_star_after": [float(np.sum(w * D[idx])), float(np.sqrt(np.sum(w * (D[idx] - np.sum(w * D[idx])) ** 2)))],
            "n_star_after": [float(np.sum(w * nst[idx])), float(np.sqrt(np.sum(w * (nst[idx] - np.sum(w * nst[idx])) ** 2)))],
            "effective_sample_size": float(ess),
        }
        d = OUT / label
        d.mkdir(parents=True, exist_ok=True)
        np.savez(d / "reweight.npz", idx=idx, chi2_ref=chi_ref, chi2=chi, weights=w, low=low, Delta2_star=D[idx], n_star=nst[idx])
        json.dump(summary, open(d / "reweight.json", "w"), indent=1)
        print(json.dumps(summary, indent=1))
        plot(D[idx], nst[idx], w, low, label, d / "reweight.png")


def plot(D, n, w, low, label, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cup1d.postprocessing.literature import gaussian_constraint

    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    ax[0].scatter(D, n, s=3, c=np.where(low, "C1", "C0"), alpha=0.4)
    ax[0].set_title("forest_mpg_gp samples (orange: second blob)", fontsize=9)
    sc = ax[1].scatter(D, n, s=3 + 3000 * w, c=np.log10(np.maximum(w * len(w), 1e-3)), cmap="viridis", vmin=-3, vmax=1)
    plt.colorbar(sc, ax=ax[1], label="log10 (weight x N)")
    ax[1].set_title(f"weighted by {label} (common covariance)", fontsize=9)
    g = gaussian_constraint("gaussian_chi2_DESI_DR1")
    sx, sy, r = g["Delta2_star_err"], g["n_star_err"], g["r"]
    C = np.array([[sx ** 2, r * sx * sy], [r * sx * sy, sy ** 2]])
    ev, evec = np.linalg.eigh(C)
    th = np.linspace(0, 2 * np.pi, 200)
    for axx in ax:
        for r2, ls in ((2.30, "-"), (6.18, "--")):
            e = evec @ (np.sqrt(ev * r2)[:, None] * np.array([np.cos(th), np.sin(th)]))
            axx.plot(g["Delta2_star"] + e[0], g["n_star"] + e[1], "k", ls=ls, lw=1)
        axx.set_xlabel(r"$\Delta^2_\star$ (blinded)"), axx.set_ylabel(r"$n_\star$")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("wrote", path)


if __name__ == "__main__":
    main()
