"""Cosmic-variance covariance of a single box added to the DR1 + hires forecast.

The forecast (``configs/forecasts/DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_dr1cont``,
noiseless, DR1 contaminant truth) ignores that a simulation mock carries the cosmic variance of
one box, so its sigma(Delta2_star), sigma(n_star) understate the scatter expected for the mocks.
This takes the relative cosmic-variance covariance of a box (``cv_covariance_v3_dr1cont``),
matches its points to the forecast data vector by (z, k) (nearest k in log at the same z;
the Nyx mocks have 802 points, the forecast 799), rescales it to the forecast P1D, multiplies it
by ``scale`` (1: the box's cosmic variance; 4: its sigma doubled) and writes the npz and a
configuration with ``extra_cov_file``.

    python scripts/validation/cosmic_variance/forecast_cv/make_forecast_cv.py --box nyx_central --scale 1 4
"""
import argparse
import os
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
BASE = "DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_dr1cont"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--box", default="nyx_central")
    ap.add_argument("--scale", type=float, nargs="+", default=[1.0, 4.0])
    a = ap.parse_args()
    from cup1d.configuration import Args
    from cup1d.inference import Analysis

    src = np.load(os.path.expandvars(f"$SCRATCH/cv_covariance_v3_dr1cont/{a.box}_DESIY1_QMLE3__Karacayli2022.npz"),
                  allow_pickle=True)
    rel = np.asarray(src["cov_rel"], float)
    zs_src, k_src = np.asarray(src["full_zs"], float), np.asarray(src["full_k_ikms"], float)
    sizes_src = np.asarray(src["sizes"])
    edges_src = np.concatenate([[0], np.cumsum(sizes_src)])

    config = REPO / f"configs/forecasts/{BASE}.yaml"
    like = Analysis(Args.from_yaml(str(config), verbose=False), out_folder=None).like
    labels = list(like.data)
    idx, p_fc = [], []
    for ii, key in enumerate(labels):
        d = like.data[key]
        z, k = np.asarray(d.full_zs, float), np.asarray(d.full_k_ikms, float)
        sl = slice(edges_src[ii], edges_src[ii + 1])
        zs_b, k_b = zs_src[sl], k_src[sl]
        worst = 0.0
        for zi, ki in zip(z, k):
            cand = np.where(np.isclose(zs_b, zi))[0]
            j = cand[np.argmin(np.abs(np.log(k_b[cand] / ki)))]
            worst = max(worst, abs(np.log(k_b[j] / ki)))
            idx.append(edges_src[ii] + j)
        p_fc.append(np.asarray(d.full_P1D_kms, float))
        print(f"{key}: {len(z)} points matched to {src['data_labels'][ii]} ({sizes_src[ii]}), max |ln k ratio| {worst:.2e}")
    idx, p_fc = np.array(idx), np.concatenate(p_fc)
    rel_fc = rel[np.ix_(idx, idx)]
    sizes = [len(like.data[key].full_P1D_kms) for key in labels]
    full_zs = np.concatenate([like.data[k].full_zs for k in labels])
    full_k = np.concatenate([like.data[k].full_k_ikms for k in labels])
    for scale in a.scale:
        out = Path(os.path.expandvars(f"$SCRATCH/cv_covariance_v3_forecast/{a.box}_x{scale:g}.npz"))
        out.parent.mkdir(parents=True, exist_ok=True)
        cov = scale * rel_fc * np.outer(p_fc, p_fc)
        np.savez(out, cov=cov, cov_rel=scale * rel_fc, data_labels=np.array(labels), sizes=np.array(sizes),
                 full_zs=full_zs, full_k_ikms=full_k, source=str(src), scale=scale, box=a.box)
        cfg_out = REPO / f"configs/forecasts/{BASE}_cv_{a.box}_x{scale:g}.yaml"
        text = config.read_text()
        text += (f"\n# cosmic variance of {a.box} (covariance x {scale:g}) added: "
                 f"scripts/validation/cosmic_variance/forecast_cv/make_forecast_cv.py\n"
                 f"extra_cov_file: {out}\n")
        cfg_out.write_text(text)
        print(f"wrote {out} and {cfg_out.relative_to(REPO)}; median sqrt(diag) / P = {np.median(np.sqrt(np.diag(scale * rel_fc))):.4f}")


if __name__ == "__main__":
    main()
