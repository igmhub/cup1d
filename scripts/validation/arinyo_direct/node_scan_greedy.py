"""Greedy node scan of the arinyo_direct histories (runs ``node_scan.py`` once per node set).

Groups (user decision 2026-12-18): biases (``bias``, ``bias_eta``; 2 parameters
per node), others (``q1, q2, kvav, av, bv``; 5 per node), ``kp`` (1 per node).
From the 4/4/4 fit, one group at a time (kp, biases, others, then kp again):

- remove a node while chi2 rises by at most 2 per removed parameter (AIC);
- if no node could be removed, add one while chi2 falls by more than 2 per added
  parameter.

Every fit starts at the best fit of the current accepted node set. All fits are
kept (``node_scan_<tag>_b*_o*_k*.json``) and summarized in ``greedy_<tag>.json``.

Usage (login node, CPU; ~1-5 min per fit)::

    JAX_PLATFORMS=cpu python scripts/validation/arinyo_direct/node_scan_greedy.py --tag dr1_hires \\
        --config configs/hires/variations/arinyo_direct.yaml --start <minimizer_results.npy or node_scan json>
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).parent
PER_NODE = {"b": 2, "o": 5, "k": 1}
LIMITS = {"b": (2, 7), "o": (1, 7), "k": (1, 6)}
INDEX = {"b": 0, "o": 1, "k": 2}


def result_path(out, tag, nodes):
    return Path(out) / f"node_scan_{tag}_b{nodes[0]}_o{nodes[1]}_k{nodes[2]}.json"


def fit(config, tag, nodes, start, out, log):
    path = result_path(out, tag, nodes)
    if not path.is_file():
        command = [sys.executable, str(HERE / "node_scan.py"), "--config", config, "--tag", tag,
                   "--out", str(out), "--nodes", *map(str, nodes)]
        if start is not None:
            command += ["--start", str(start)]
        with open(Path(out) / f"{path.stem}.log", "w") as handle:
            subprocess.run(command, check=True, stdout=handle, stderr=subprocess.STDOUT)
    result = json.loads(path.read_text())
    log(f"  b{nodes[0]} o{nodes[1]} k{nodes[2]}: chi2 {result['chi2']:.2f} ({result['n_free']} free)")
    return path, result


def run(config, tag, start, out, first=(4, 4, 4), log=print):
    Path(out).mkdir(parents=True, exist_ok=True)
    history = []
    nodes = list(first)
    path, best = fit(config, tag, nodes, start, out, log)
    history.append({"nodes": list(nodes), "chi2": best["chi2"], "n_free": best["n_free"], "accepted": True,
                    "step": "start"})
    for group in ("k", "b", "o", "k"):
        i, removed = INDEX[group], False
        for direction in (-1, +1):
            if direction > 0 and removed:
                break
            while LIMITS[group][0] <= nodes[i] + direction <= LIMITS[group][1]:
                trial = list(nodes)
                trial[i] += direction
                t_path, t_res = fit(config, tag, trial, path, out, log)
                delta = t_res["chi2"] - best["chi2"]
                k = PER_NODE[group]
                ok = delta <= 2 * k if direction < 0 else delta < -2 * k
                history.append({"nodes": trial, "chi2": t_res["chi2"], "n_free": t_res["n_free"], "accepted": ok,
                                "step": f"{group}{'-' if direction < 0 else '+'}", "delta_chi2": delta})
                if not ok:
                    break
                nodes, path, best = trial, t_path, t_res
                removed = removed or direction < 0
    summary = {"tag": tag, "config": config, "final_nodes": nodes, "final": str(path), "history": history}
    (Path(out) / f"greedy_{tag}.json").write_text(json.dumps(summary, indent=1))
    log(f"{tag}: final nodes biases {nodes[0]}, others {nodes[1]}, kp {nodes[2]}: chi2 {best['chi2']:.2f}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--config", default="configs/hires/variations/arinyo_direct.yaml")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--start", default=None)
    parser.add_argument("--out", default=os.path.join(os.environ.get("SCRATCH", "."), "arinyo_direct", "nodes"))
    a = parser.parse_args()
    run(a.config, a.tag, a.start, a.out, log=lambda s: print(s, flush=True))


if __name__ == "__main__":
    main()
