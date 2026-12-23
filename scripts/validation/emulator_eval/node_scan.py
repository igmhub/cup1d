"""Collect a redshift-node scan of minimizers into one table (node_scan.json) from their logs.

    python node_scan.py <dir with logs> ref=<log> name=<log> [...] --ref-free 50 --out node_scan.json

Each log is a ``data_sampler.py --stage minimize`` log: the final chi2 ("Minimizer done: chi2 = ..."), the
number of free parameters, the blinded Delta2_star and n_star printed by the fitter, and whether the best fit is
locally convex. Used for the forest_mpg7a kF_filt / pressure / thermal node scan (2026-12-20).
"""

import argparse
import json
import re


def parse(path):
    text = open(path).read()
    out = {}
    m = re.findall(r"Minimizer done: chi2 = ([0-9.]+)", text) or re.findall(r"^chi2 [0-9.]+ -> ([0-9.]+)", text, re.M)
    out["chi2"] = float(m[-1]) if m else None
    m = re.findall(r"^(\d+) free parameters", text, re.M)
    out["n_free"] = int(m[-1]) if m else None
    for k in ("Delta2_star", "n_star"):
        m = re.findall(rf"^{k} (-?[0-9.]+)", text, re.M)
        out[k] = float(m[-1]) if m else None
    out["note"] = "hull edge (no errors)" if "not locally convex" in text else ""
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="name=log")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for arg in a.runs:
        name, path = arg.split("=", 1)
        r = parse(path)
        r["name"] = name
        rows.append(r)
    ref = rows[0]["chi2"]
    for r in rows:
        r["dchi2"] = (r["chi2"] - ref) if r["chi2"] is not None else float("nan")
        print(f"{r['name']:16s} free {r['n_free']}  chi2 {r['chi2']}  d {r['dchi2']:+.2f}  "
              f"D2* {r['Delta2_star']}  n* {r['n_star']}  {r['note']}")
    json.dump(rows, open(a.out, "w"), indent=1)
