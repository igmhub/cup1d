"""Stepwise selection of the IGM redshift nodes with CMA-ES fits (2026-12-20).

    python stepwise_nodes.py <base_config.yaml> <ic_file.npy> <work_dir> [--lanes 2] [--seeds 0 1] [--threshold 2]

Starts from 4 nodes for every IGM family (tau_eff, sigT_kms, gamma, kF_kms, kF_filt_kms). Each step fits every
model one node away (one family with one node fewer or one more, 1 to 7 nodes) with CMA-ES (global_min.py, best
of --seeds, each started from the current model's best fit interpolated onto the new nodes), then:
  1. if removing a node raises chi2 by less than --threshold (2: one parameter's worth, AIC), remove the node
     whose removal costs least;
  2. else, if adding a node lowers chi2 by more than --threshold, add the node that gains most;
  3. else stop.
Writes <work_dir>/steps.json and <work_dir>/table.md (every candidate of every step, with the decision).
The base config gives everything but the node counts (data, emulator, covariance); out_folder is unused.
"""

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

FAMILIES = ["tau_eff", "sigT_kms", "gamma", "kF_kms", "kF_filt_kms"]
HERE = Path(__file__).resolve().parent
PY = os.path.expanduser("~/miniconda3/envs/lace/bin/python")


def key(nodes):
    return "_".join(f"{f[:4]}{nodes[f]}" for f in FAMILIES)


def write_config(base, nodes, path):
    cfg = yaml.safe_load(open(base))
    cfg["fid_igm"] = cfg.get("fid_igm") or {}
    for f in FAMILIES:
        cfg["fid_igm"][f"n_{f}"] = int(nodes[f])
    yaml.safe_dump(cfg, open(path, "w"), sort_keys=False)


def fit(base, nodes, ic, work, seeds):
    """Best of the seeds for one node layout (cached in work/<key>/)."""
    d = Path(work) / key(nodes)
    d.mkdir(parents=True, exist_ok=True)
    cfg = d / "config.yaml"
    write_config(base, nodes, cfg)
    results = []
    for seed, sigma in zip(seeds, [0.05, 0.2, 0.1, 0.3]):
        out = d / f"seed{seed}.json"
        if not out.exists():
            cmd = [PY, str(HERE / "global_min.py"), str(cfg), "--start-ic", str(ic), "--method", "cmaes",
                   "--seed", str(seed), "--sigma", str(sigma), "--max-evals", "300000", "--out", str(out),
                   "--save-ic", str(d / f"seed{seed}_ic.npy")]
            with open(d / f"seed{seed}.log", "w") as log:
                subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
        if out.exists():
            results.append(json.load(open(out)) | {"ic": str(d / f"seed{seed}_ic.npy")})
    if not results:
        return None
    best = min(results, key=lambda r: r["chi2"])
    return {"nodes": dict(nodes), "key": key(nodes), "chi2": best["chi2"], "runs": sorted(r["chi2"] for r in results),
            "Delta2_star": best["star"]["best"]["Delta2_star"], "n_star": best["star"]["best"]["n_star"],
            "n_free": best["n_free"], "ic": best["ic"]}


def neighbours(nodes):
    out = []
    for f in FAMILIES:
        for step in (-1, +1):
            n = nodes[f] + step
            if 1 <= n <= 7:
                cand = dict(nodes)
                cand[f] = n
                out.append((f, step, cand))
    return out


def table(steps, path):
    lines = ["| step | move | nodes (tau, sigT, gamma, kF, kF_filt) | free | chi2 | dchi2 vs current | Delta2_star | "
             "n_star | runs | decision |", "|---|---|---|---|---|---|---|---|---|---|"]
    for s in steps:
        cur = s["current"]
        lines.append(f"| {s['step']} | current | {', '.join(str(cur['nodes'][f]) for f in FAMILIES)} | {cur['n_free']} | "
                     f"{cur['chi2']:.2f} | 0 | {cur['Delta2_star']:.4f} | {cur['n_star']:.4f} | "
                     f"{', '.join(f'{c:.2f}' for c in cur['runs'])} | |")
        for c in s["candidates"]:
            if c["fit"] is None:
                lines.append(f"| {s['step']} | {c['family']} {c['step']:+d} | — | — | failed | | | | | |")
                continue
            r = c["fit"]
            mark = "**accepted**" if c.get("accepted") else ""
            lines.append(f"| {s['step']} | {c['family']} {c['step']:+d} | {', '.join(str(r['nodes'][f]) for f in FAMILIES)} | "
                         f"{r['n_free']} | {r['chi2']:.2f} | {r['chi2'] - cur['chi2']:+.2f} | {r['Delta2_star']:.4f} | "
                         f"{r['n_star']:.4f} | {', '.join(f'{x:.2f}' for x in r['runs'])} | {mark} |")
        lines.append(f"| {s['step']} | → | {s['decision']} | | | | | | | |")
    open(path, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("ic")
    ap.add_argument("work")
    ap.add_argument("--lanes", type=int, default=2)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--threshold", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=8)
    a = ap.parse_args()
    Path(a.work).mkdir(parents=True, exist_ok=True)
    nodes = {f: 4 for f in FAMILIES}
    current = fit(a.base, nodes, a.ic, a.work, a.seeds + [2])  # the start gets one extra seed
    steps = []
    visited = {key(nodes)}
    for step in range(1, a.max_steps + 1):
        cands = [(f, s, c) for f, s, c in neighbours(nodes) if key(c) not in visited]
        with ThreadPoolExecutor(a.lanes) as pool:
            fits = list(pool.map(lambda t: fit(a.base, t[2], current["ic"], a.work, a.seeds), cands))
        rec = [{"family": f, "step": s, "fit": r} for (f, s, c), r in zip(cands, fits)]
        removals = [x for x in rec if x["step"] < 0 and x["fit"]]
        additions = [x for x in rec if x["step"] > 0 and x["fit"]]
        decision, chosen = "stop: no node removable (cost > threshold) and none worth adding", None
        if removals:
            r = min(removals, key=lambda x: x["fit"]["chi2"])
            if r["fit"]["chi2"] - current["chi2"] < a.threshold:
                chosen, decision = r, f"remove one {r['family']} node (dchi2 {r['fit']['chi2'] - current['chi2']:+.2f})"
        if chosen is None and additions:
            r = min(additions, key=lambda x: x["fit"]["chi2"])
            if current["chi2"] - r["fit"]["chi2"] > a.threshold:
                chosen, decision = r, f"add one {r['family']} node (dchi2 {r['fit']['chi2'] - current['chi2']:+.2f})"
        if chosen:
            chosen["accepted"] = True
        steps.append({"step": step, "current": current, "candidates": rec, "decision": decision})
        json.dump(steps, open(Path(a.work) / "steps.json", "w"), indent=1)
        table(steps, Path(a.work) / "table.md")
        print(f"step {step}: {decision}", flush=True)
        if chosen is None:
            break
        nodes = chosen["fit"]["nodes"]
        visited.add(key(nodes))
        current = chosen["fit"]
