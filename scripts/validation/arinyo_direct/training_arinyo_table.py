"""Arinyo coefficients of the forest_mpg_gp training simulations -> ``data/arinyo/training_arinyo.json``.

One curve per training simulation and mean-flux rescaling (30 x 5) at the 11
snapshot redshifts, from ForestFlow's ``GadgetArchive3D`` fits
(``arinyo_fixp3d``, the targets of the GP), summarized per redshift (min, 5,
50, 95 percentiles, max) and, for the coefficients of one sign, by the range
of per-curve power laws ``|c(z)| = exp(ln_amp) ((1+z)/(1+z_0))^slope``
(least squares in log over every snapshot, ``z_0 = 3``). Read by
:mod:`cup1d.models.arinyo` (fiducial values and flat priors of
``arinyo_direct``) and by the Arinyo-history figures (training range).
``beta = bias_eta f / bias`` with the growth rate ``f_p`` of each snapshot.

Run (about 10 s): ``python scripts/validation/arinyo_direct/training_arinyo_table.py``
"""

import json
import os
from pathlib import Path

import numpy as np

from cup1d.utils.utils import get_path_repo


Z_0 = 3.0


def main():
    from forestflow.archive import GadgetArchive3D

    archive = GadgetArchive3D()
    zs = np.unique(archive.list_sim_redshifts)
    labels = list(archive.training_data[0]["arinyo_fixp3d"])
    sims = list(archive.list_sim_cube)
    n_resc = len(archive.scalings_avail)
    curves = {name: np.full((len(sims), n_resc, len(zs)), np.nan) for name in labels + ["beta", "mF"]}
    for snap in archive.training_data:
        index = (sims.index(snap["sim_label"]), snap["ind_rescaling"], int(np.argmin(np.abs(zs - snap["z"]))))
        fit = snap["arinyo_fixp3d"]
        for name in labels:
            curves[name][index] = fit[name]
        curves["bias"][index] = -abs(fit["bias"])  # ForestFlow convention: negative bias
        curves["beta"][index] = fit["bias_eta"] * snap["f_p"] / -abs(fit["bias"])
        curves["mF"][index] = snap["mF"]
    out = {name: values.reshape(-1, len(zs)) for name, values in curves.items()}
    if any(np.isnan(v).any() for v in out.values()):
        raise ValueError("missing training snapshots")
    x = np.log((1 + zs) / (1 + Z_0))
    table = {"source": "forestflow GadgetArchive3D arinyo_fixp3d (forest_mpg_gp training set)",
             "z": zs.tolist(), "z_0": Z_0, "n_curves": int(out["bias"].shape[0]),
             "quantiles": ["min", "p5", "p50", "p95", "max"], "per_z": {}, "power_law": {}}
    for name, values in out.items():
        table["per_z"][name] = np.stack([values.min(0), *np.percentile(values, [5, 50, 95], axis=0),
                                         values.max(0)]).round(6).tolist()
        if np.all(values > 0) or np.all(values < 0):
            slope, ln_amp = np.polyfit(x, np.log(np.abs(values)).T, 1)
            table["power_law"][name] = {
                "ln_amp": [float(ln_amp.min()), float(np.median(ln_amp)), float(ln_amp.max())],
                "slope": [float(slope.min()), float(np.median(slope)), float(slope.max())]}
    path = Path(get_path_repo("cup1d")) / "data" / "arinyo" / "training_arinyo.json"
    path.write_text(json.dumps(table, indent=1))
    print(f"wrote {path}: {len(sims)} simulations x {n_resc} rescalings x {len(zs)} redshifts")
    # every curve, for figures and studies (not committed: npz)
    cache = Path(os.environ.get("SCRATCH", "/tmp")) / "arinyo_direct" / "training_arinyo_curves.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, z=zs, labels=np.asarray(labels), sims=np.repeat(sims, n_resc), **out)
    print(f"wrote {cache}")


if __name__ == "__main__":
    main()
