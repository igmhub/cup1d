"""Fit a given list of IGM node layouts with CMA-ES (best of several seeds) and tabulate them (2026-12-20).

    python node_models.py <base_config.yaml> <ic_file.npy> <work_dir> 5,5,5,4,4 5,5,5,3,4 ... [--ref 5,5,5,4,4]
        [--lanes 3] [--seeds 0 1]

Layouts are node counts for (tau_eff, sigT_kms, gamma, kF_kms, kF_filt_kms). Fits are cached in <work_dir>/<key>/
(shared with stepwise_nodes.py). Writes <work_dir>/models_<ref>.md: chi2, dchi2 against --ref, Delta2_star, n_star,
all runs.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from stepwise_nodes import FAMILIES, fit

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("ic")
    ap.add_argument("work")
    ap.add_argument("layouts", nargs="+")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--lanes", type=int, default=3)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    layouts = [dict(zip(FAMILIES, map(int, s.split(",")))) for s in a.layouts]
    with ThreadPoolExecutor(a.lanes) as pool:
        fits = list(pool.map(lambda n: fit(a.base, n, a.ic, a.work, a.seeds), layouts))
    ref = next((f for f, s in zip(fits, a.layouts) if s == a.ref), fits[0])
    lines = ["| nodes (tau, sigT, gamma, kF, kF_filt) | free | chi2 | dchi2 | Delta2_star | n_star | dDelta2_star [sigma] | "
             "dn_star [sigma] | runs |", "|---|---|---|---|---|---|---|---|---|"]
    for f in fits:
        if f is None:
            continue
        lines.append(f"| {', '.join(str(f['nodes'][x]) for x in FAMILIES)} | {f['n_free']} | {f['chi2']:.2f} | "
                     f"{f['chi2'] - ref['chi2']:+.2f} | {f['Delta2_star']:.4f} | {f['n_star']:.4f} | "
                     f"{(f['Delta2_star'] - ref['Delta2_star']) / 0.033:+.2f} | {(f['n_star'] - ref['n_star']) / 0.024:+.2f} | "
                     f"{', '.join(f'{c:.2f}' for c in f['runs'])} |")
    out = Path(a.work) / f"models_{(a.ref or a.layouts[0]).replace(',', '')}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())
