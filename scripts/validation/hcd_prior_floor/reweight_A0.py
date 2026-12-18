"""Preview a change of the HCD soft floor A0 by importance-reweighting an exp_soft chain.

The chain samples u = ln(A + A0_old), flat in u: p(A) ∝ 1/(A + A0_old) on [0, Amax]. A new floor A0_new
(same A range) changes the prior to p'(A) ∝ 1/(A + A0_new) / ln((Amax + A0_new)/A0_new), so each sample gets
weight Π_HCD p'(A)/p(A). The likelihood is unchanged. Valid while the effective sample size stays large;
indicative only for an unconverged chain.

    python reweight_A0.py <chain_folder> [A0 per family as  LLS=0.05 ...]
"""
import sys

import numpy as np

from cup1d.postprocessing.posterior.samples import PosteriorSamples
from cup1d.utils.otypes import SOFT_FLOOR

FAMILIES = {"HCD_damp1": "LLS", "HCD_damp2": "sub-DLA", "HCD_damp3": "small DLA", "HCD_damp4": "large DLA"}


def reweight(samples, a0_new):
    """Log weights for the floors ``a0_new`` ({family: A0}); families left out keep SOFT_FLOOR."""
    logw = np.zeros(len(samples.weights))
    for name in samples.names:
        family = name.rsplit("_", 1)[0]
        if family not in a0_new:
            continue
        low, high = samples.bounds[name]
        amax = np.exp(high) - SOFT_FLOOR
        amp = np.exp(samples.column(name)) - SOFT_FLOOR
        new = a0_new[family]
        logw += (np.log(amp + SOFT_FLOOR) - np.log(amp + new)
                 + np.log(np.log((amax + SOFT_FLOOR) / SOFT_FLOOR)) - np.log(np.log((amax + new) / new)))
    return logw


def summary(samples, logw):
    w = samples.weights * np.exp(logw - logw.max())
    w /= w.sum()
    ess = 1 / np.sum(w ** 2)
    out = {"ess": ess}
    for star in ("Delta2_star", "n_star"):
        x = samples.column(star)
        m = np.sum(w * x)
        out[star] = (m, np.sqrt(np.sum(w * (x - m) ** 2)))
    for name in samples.names:
        if name.startswith("HCD_damp1"):
            amp = np.exp(samples.column(name)) - SOFT_FLOOR
            out[name + "_P(A<0.01)"] = np.sum(w * (amp < 0.01))
    return out


def main():
    folder = sys.argv[1]
    samples = PosteriorSamples.from_cup1d_folder(folder, blinded=True)
    cases = {"A0 = 1e-3 (chain)": {}}
    for a0 in (3e-4, 3e-3, 1e-2, np.exp(-4), np.exp(-3)):
        cases[f"A0 = {a0:.3g} (ln {np.log(a0):.1f}) all"] = {f: a0 for f in FAMILIES}
    for a0 in (1e-2, np.exp(-4), np.exp(-3)):
        cases[f"A0 = {a0:.3g} (ln {np.log(a0):.1f}) LLS only"] = {"HCD_damp1": a0}
    base = summary(samples, np.zeros(len(samples.weights)))
    print(f"{'case':38s} {'ESS':>7s} {'Delta2_star':>16s} {'shift':>7s} {'n_star':>17s} {'shift':>7s}  P(A_LLS<0.01) z0/z1")
    for label, a0 in cases.items():
        s = summary(samples, reweight(samples, a0))
        shifts = [(s[k][0] - base[k][0]) / base[k][1] for k in ("Delta2_star", "n_star")]
        lls = " ".join(f"{v:.2f}" for k, v in s.items() if k.endswith("P(A<0.01)"))
        print(f"{label:38s} {s['ess']:7.0f} {s['Delta2_star'][0]:.3f} ± {s['Delta2_star'][1]:.4f} {shifts[0]:+6.2f}σ "
              f"{s['n_star'][0]:.3f} ± {s['n_star'][1]:.4f} {shifts[1]:+6.2f}σ  {lls}")


if __name__ == "__main__":
    main()
