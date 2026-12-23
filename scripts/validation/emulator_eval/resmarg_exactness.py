"""Exactness of the JAX analytic marginalization of R_coeff (2026-12-20).

    python resmarg_exactness.py <lin.yaml> <marg.yaml> <centre global_min json of the lin or exp model> [--n 8]

lin: R_form linear, R_coeff sampled; marg: the same with analytic_marg {R_coeff: sigma}. At points around the centre
(other parameters jittered), checks that the sampled-linear chi2 at R_coeff = 0 equals the marginal chi2_at_zero, and
at R_coeff = the conditional best fit of the marginal likelihood equals its chi2_profile; and that no R_coeff in a
neighbourhood of that best fit gives a lower objective (profile = chi2 + a' S^-1 a).
"""
import argparse
import json
import os

os.environ.setdefault("JAX_ENABLE_X64", "1")
import jax.numpy as jnp
import numpy as np

from cup1d.configuration import Args
from cup1d.inference import Analysis

ap = argparse.ArgumentParser()
ap.add_argument("lin"); ap.add_argument("marg"); ap.add_argument("centre"); ap.add_argument("--n", type=int, default=8)
a = ap.parse_args()
fit = {}
for k in ("lin", "marg"):
    args = Args.from_yaml(getattr(a, k), verbose=False)
    an = Analysis(args, out_folder=args.out_folder)
    fit[k] = an.fitter
L, Mg = fit["lin"], fit["marg"]
cl, cm = L.compiled_residuals, Mg.compiled_residuals
nl, nm = list(cl.names), list(cm.names)
sig = np.asarray(cm.prepared.marg_sigma)
r_names = list(cm.prepared.marg_names)
print("lin free", len(nl), "marg free", len(nm), "marginalized", r_names, "sigma", sig[0])
c = json.load(open(a.centre))
centre = dict(zip(c["names"], c["x"]))
rng = np.random.default_rng(1)
lo_l, up_l = np.asarray(cl.prepared.lower), np.asarray(cl.prepared.upper)
lo_m, up_m = np.asarray(cm.prepared.lower), np.asarray(cm.prepared.upper)
cubes_m = np.array([[np.clip(centre.get(n, 0.5) + (0 if i == 0 else rng.normal(0, 0.01)), 0, 1) for n in nm]
                    for i in range(a.n)])
from cup1d.numerics.likelihood import build_log_density
ev_m, tp_m = build_log_density(cm.prepared, cm.backend)
ev_l, tp_l = build_log_density(cl.prepared, cl.backend)
out = ev_m(tp_m(jnp.asarray(cubes_m)))
theta_m = np.asarray(tp_m(jnp.asarray(cubes_m)))
best = np.asarray(out["marg_best"])
worst = {}
for i in range(a.n):
    th = {n: theta_m[i, j] for j, n in enumerate(nm)}
    row0 = np.array([th[n] if n in th else 0.0 for n in nl])
    rowb = np.array([th[n] if n in th else best[i, r_names.index(n)] for n in nl])
    o0 = ev_l(jnp.asarray(row0[None]))
    ob = ev_l(jnp.asarray(rowb[None]))
    d0 = float(o0["chi2"][0] - out["chi2_at_zero"][i])
    db = float(ob["chi2"][0] - out["chi2_profile"][i])
    # local optimality of the conditional best fit for the profile objective
    prof_b = float(ob["chi2"][0]) + float(np.sum(best[i] ** 2 / sig ** 2))
    lower = 0
    for _ in range(20):
        rowp = rowb.copy()
        for n in r_names:
            rowp[nl.index(n)] += rng.normal(0, 1e-3)
        ap_ = np.array([rowp[nl.index(n)] for n in r_names])
        prof_p = float(ev_l(jnp.asarray(rowp[None]))["chi2"][0]) + float(np.sum(ap_ ** 2 / sig ** 2))
        lower += prof_p < prof_b - 1e-9
    print(f"point {i}: support {bool(out['support'][i])} chi2(a=0) diff {d0:+.2e}  chi2 at best diff {db:+.2e}  "
          f"chi2_profile {float(out['chi2_profile'][i]):.4f}  marginal {float(out['chi2'][i]):.4f}  "
          f"logdet {float(out['marg_logdet'][i]):.3f}  perturbations lower: {lower}/20  "
          f"R best {np.round(best[i], 4).tolist() if i == 0 else ''}")
