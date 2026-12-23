"""kF_Mpc - kF_filt_Mpc plane of the training set (mpg_filt hull suite) with the best fits of sampled-filtering runs.

    python scripts/validation/emulator_eval/filtering_plane.py <config.yaml>=<chain_N folder> [...] --out fig.png

Each config/results pair is evaluated at its minimizer best fit (emulator inputs at the data redshifts). Shows how
far the fit sits from the narrow kF_filt/kF band of the simulations, which bounds the fit through the hull.
"""
import argparse

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from cup1d.configuration import Args
    from cup1d.inference import Analysis
    from cup1d.emulator.utils_sims import get_training_hc

    P, pts, _, _ = get_training_hc("mpg_filt")
    jk, jf, jm = P.index("kF_Mpc"), P.index("kF_filt_Mpc"), P.index("mF")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.3))
    for k, y in ((0, pts[:, jf]), (1, pts[:, jf] / pts[:, jk])):
        sc = ax[k].scatter(pts[:, jk], y, c=pts[:, jm], s=6, cmap="viridis", label="training snapshots")
    plt.colorbar(sc, ax=ax[1], label="mF of the snapshot (low = high z)")
    for i, run in enumerate(a.runs):
        cfg, folder = run.split("=", 1)
        args = Args.from_yaml(cfg, verbose=False, path_out="/pscratch/sd/j/jjchaves/emulator_eval/check")
        fitter = Analysis(args, out_folder=None).fitter
        like = fitter.like
        res = np.load(folder + "/minimizer_results.npy", allow_pickle=True).item()
        names = list(like.free_params)
        cube = np.asarray(res["fit"]["mle_cube"], float)
        values = {n: np.array([fitter.value_from_cube(n, c)]) for n, c in zip(names, cube)}
        z = np.asarray(like._union_emulator_grid()[0], float)
        call = like.theory.get_emulator_calls(z, like_params=values, return_dkms_diMpc=False)
        kf, kfilt = np.asarray(call["kF_Mpc"])[0], np.asarray(call["kF_filt_Mpc"])[0]
        lab = f"{args.emulator_label}: best fit ({folder.rstrip('/').split('/')[-2]})"
        for k, y in ((0, kfilt), (1, kfilt / kf)):
            ax[k].plot(kf, y, "*-", color=f"C{3 + i}", ms=8, label=lab if k == 0 else None)
            ax[k].annotate(f"z={z[0]:.1f}", (kf[0], y[0]), fontsize=7, xytext=(4, -10), textcoords="offset points")
    ax[0].set_xlabel("kF_Mpc"), ax[0].set_ylabel("kF_filt_Mpc"), ax[0].legend(fontsize=7)
    ax[1].set_xlabel("kF_Mpc"), ax[1].set_ylabel("kF_filt / kF")
    fig.tight_layout()
    fig.savefig(a.out, dpi=100)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
