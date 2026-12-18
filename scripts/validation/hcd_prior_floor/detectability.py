"""Detectability of each HCD term: the amplitude A_det at which switching it on changes the model by
Delta chi2 = 1 (whitened by the likelihood covariance), at a best fit.

    JAX_PLATFORMS=cpu JAX_ENABLE_X64=1 python scripts/validation/hcd_prior_floor/detectability.py \
        <minimizer_results.npy> <config.yaml> [label]

For each family HCD_damp1-4 the amplitude is set constant in z (same A at both nodes), the other
parameters stay at the best fit, and Delta chi2(A) = |W (m(A) - m(A_0))|^2 with A_0 = 1e-8 (off);
it depends on the model and the covariance only, not on the data values. Prints A_det (Delta chi2 = 1),
the A of Delta chi2 = 0.1 and 4, the best-fit A of each node, and where the log-prior floor
(ln A = -10) sits relative to A_det.
"""
import sys

import numpy as np

from cup1d import Analysis, Args
from cup1d.numerics.minimize import CompiledResiduals

FAMILIES = {"HCD_damp1": "LLS", "HCD_damp2": "sub-DLA", "HCD_damp3": "small DLA", "HCD_damp4": "large DLA"}
FLOOR = np.exp(-10.0)


def main():
    result, config, *label = sys.argv[1:]
    label = label[0] if label else config
    fit = np.load(result, allow_pickle=True).item()
    args = Args.from_yaml(config, verbose=False)
    args.numerical_backend = "numpy"
    analysis = Analysis(args, out_folder="/pscratch/sd/j/jjchaves/setup_profile/hcdfloor", create_output=False)
    fitter, like = analysis.fitter, analysis.like
    names = list(like.free_params)
    cube0 = np.asarray(fit["fit"]["mle_cube"], dtype=float)
    best = {n: fitter.value_from_cube(n, cube0[i]) for i, n in enumerate(names)}
    otype = {n: like.free_params[n].get("otype", fit.get("parameter_otypes", {}).get(n)) for n in names}
    compiled = CompiledResiduals(like)
    n_res = len(np.asarray(compiled.residuals(cube0)))

    def sampled(name, A):
        kind = otype[name] or args.fid_cont.get(name.rsplit("_", 1)[0] + "_otype")
        return np.log(A) if kind == "exp" else (np.sqrt(A) if kind == "square" else A)

    def residual(family, A):
        values = dict(best)
        for n in names:
            if n.startswith(family + "_"):
                lo, hi = like.free_params[n]["min_value"], like.free_params[n]["max_value"]
                inset = 1e-9 * (hi - lo)  # the prior edges themselves are outside the support
                values[n] = float(np.clip(sampled(n, A), lo + inset, hi - inset))
        cube = fitter.sampling_point_from_parameters(values)
        return np.asarray(compiled.residuals(cube))[:n_res]

    grid = np.logspace(-6, 0, 121)
    print(f">> {label}")
    print(">> family     otype  A best fit (nodes)        A(dchi2=0.1)  A_det(dchi2=1)  A(dchi2=4)  ln(A_det/floor)")
    for family, title in FAMILIES.items():
        nodes = [n for n in names if n.startswith(family + "_")]
        if not nodes:
            continue
        r0 = residual(family, 1e-8)
        d = np.array([np.sum((residual(family, A) - r0) ** 2) for A in grid])
        at = lambda level: float(np.interp(level, d, grid)) if d.max() > level else np.nan
        kind = otype[nodes[0]] or args.fid_cont.get(family + "_otype")
        bests = []
        for n in nodes:
            v = best[n]
            bests.append(np.exp(v) if kind == "exp" else (v ** 2 if kind == "square" else v))
        a_det = at(1.0)
        print(f">> {family} ({title:9s}) {kind:6s} " + ", ".join(f"{b:.2e}" for b in bests).ljust(24)
              + f"  {at(0.1):.2e}      {a_det:.2e}        {at(4.0):.2e}    {np.log(a_det / FLOOR):.1f}", flush=True)


if __name__ == "__main__":
    main()
