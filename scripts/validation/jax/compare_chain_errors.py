"""Posterior widths of a NUTS chain, optionally against an emcee chain.

    python compare_chain_errors.py NUTS_CHAIN_FOLDER [EMCEE_CHAIN_FOLDER] [--out FILE.json]

Reads both folders with :meth:`PosteriorSamples.from_cup1d_folder` (physical
parameters plus the star parameters, as stored: blinded values stay blinded).
For each parameter: mean, standard deviation, 16/50/84 percentiles, and (with
a truth, i.e. a mock) ``(mean - truth) / sd``. With an emcee folder: the ratio
``sd_nuts / sd_emcee``, the mean shift in units of the emcee sd, and the
combined Monte Carlo error of that shift (MCSE from the NUTS bulk ESS and
from emcee's autocorrelation time of the stored chain). The NUTS sampler
diagnostics (R-hat, bulk/tail ESS, divergences) are printed first: widths
from a chain that fails them are not meaningful.
"""

import argparse
import json
import os

import numpy as np

from cup1d.postprocessing.posterior.samples import PosteriorSamples


def manifest(folder):
    path = os.path.join(folder, "sampler_results.npy")
    return np.load(path, allow_pickle=True).item() if os.path.exists(path) else {}


def ess_per_column(folder, names):
    """ESS of each named column: NUTS rank-normalized bulk ESS, emcee from tau."""
    from cup1d.inference.numpyro_sampler import bulk_ess
    from cup1d.postprocessing.chains.products import load_parameter_bounds

    payload = manifest(folder)
    chain = np.load(os.path.join(folder, "chain.npy"), mmap_mode="r")
    from cup1d.inference.derived import load_star_blobs

    blobs = load_star_blobs(folder)
    stored, _ = load_parameter_bounds(folder)
    blob_names = list(payload.get("blob_names", []))
    out = {}
    for name in names:
        if name in stored:
            x = np.asarray(chain[..., stored.index(name)])
        elif name in blob_names:
            x = np.asarray(blobs[..., blob_names.index(name)])
        else:
            continue
        # (step|draw, walker|chain) -> (chain, draw)
        x = x.T
        if payload.get("sampler") == "nuts":
            out[name] = bulk_ess(x)
        else:
            import emcee

            tau = float(emcee.autocorr.integrated_time(x.T[:, :, None], tol=0)[0])
            out[name] = x.size / max(tau, 1.0)
    return out


def summarize(samples, folder):
    payload = manifest(folder)
    truth = payload.get("truth") or {}
    ess = ess_per_column(folder, samples.names)
    rows = {}
    for name in samples.names:
        x = samples.column(name)
        q16, q50, q84 = np.quantile(x, [0.16, 0.5, 0.84])
        row = {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "q16": float(q16),
               "q50": float(q50), "q84": float(q84), "ess": ess.get(name)}
        if name in truth and np.isfinite(truth[name]):
            row["truth"] = float(truth[name])
            row["bias_over_sd"] = (row["mean"] - row["truth"]) / row["sd"]
        rows[name] = row
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("nuts")
    parser.add_argument("emcee", nargs="?")
    parser.add_argument("--out")
    args = parser.parse_args()
    report = {"nuts_folder": os.path.abspath(args.nuts)}
    diagnostics = manifest(args.nuts).get("sampler_diagnostics") or {}
    report["nuts_diagnostics"] = {key: diagnostics.get(key) for key in
                                  ("max_rhat", "min_ess_bulk", "min_ess_tail", "divergences",
                                   "tree_depth_saturated", "mean_accept_prob", "seconds", "gates")}
    print("NUTS diagnostics:", json.dumps(report["nuts_diagnostics"], default=float))
    nuts = summarize(PosteriorSamples.from_cup1d_folder(args.nuts), args.nuts)
    report["nuts"] = nuts
    header = f"{'parameter':<18}{'mean':>12}{'sd':>11}{'(m-t)/sd':>10}"
    if args.emcee:
        emcee_rows = summarize(PosteriorSamples.from_cup1d_folder(args.emcee), args.emcee)
        report["emcee_folder"] = os.path.abspath(args.emcee)
        report["emcee"] = emcee_rows
        header += f"{'sd_emcee':>11}{'sd ratio':>10}{'shift/sd_e':>11}{'mcse/sd_e':>10}"
    print(header)
    comparison = {}
    for name, row in nuts.items():
        line = f"{name:<18}{row['mean']:>12.5g}{row['sd']:>11.4g}"
        line += f"{row['bias_over_sd']:>10.2f}" if "bias_over_sd" in row else f"{'':>10}"
        if args.emcee and name in emcee_rows:
            other = emcee_rows[name]
            mcse = np.hypot(row["sd"] / np.sqrt(row["ess"] or np.nan),
                            other["sd"] / np.sqrt(other["ess"] or np.nan))
            comparison[name] = {"sd_ratio": row["sd"] / other["sd"],
                                "shift_over_sd_emcee": (row["mean"] - other["mean"]) / other["sd"],
                                "mcse_of_shift_over_sd_emcee": float(mcse / other["sd"])}
            c = comparison[name]
            line += (f"{other['sd']:>11.4g}{c['sd_ratio']:>10.3f}{c['shift_over_sd_emcee']:>11.3f}"
                     f"{c['mcse_of_shift_over_sd_emcee']:>10.3f}")
        print(line)
    if comparison:
        report["comparison"] = comparison
        ratios = np.array([c["sd_ratio"] for c in comparison.values()])
        print(f"sd ratio NUTS/emcee: median {np.median(ratios):.3f}, range "
              f"{ratios.min():.3f}-{ratios.max():.3f} over {len(ratios)} parameters")
    if args.out:
        json.dump(report, open(args.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
