"""Rays from the emulator centre (mpg_central IGM, fiducial cosmology) to posterior samples of a chain.

For each sample theta_p of the chain, the emulator-relevant parameters (cosmology and IGM coefficients) move
along theta(t) = theta_c + t (theta_p - theta_c), t = 0 (centre) to 1 (sample) and beyond (--t_max). At every t
and data redshift: the emulator inputs, whether they are inside the training hull (2D projections, the hull of
the chain's own configuration), the Arinyo coefficients and the Lyman-alpha P1D of the emulator alone (no
contaminants) at a few k. Figures: d ln P1D / dt and d ln|Arinyo| / dt along each ray, dashed where outside
the hull; a summary with all rays at three redshifts.

    python scripts/validation/emulator_rays/rays.py <chain_N> --out <folder> [--n_per_branch 4]

Samples are split in two branches by gamma_1 (the two Delta2_star blobs of the DR1+hires forest_mpg chain,
problem #20): unit-cube gamma_1 below --branch_cut is the low-gamma (upper Delta2_star) blob.
"""
import argparse
import json
from pathlib import Path

import numpy as np

EMU_PARAMS = ("As", "ns", "tau_eff", "sigT_kms", "gamma", "kF_kms")
K_IMPC = (0.5, 1.0, 2.0, 4.0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("chain")
    p.add_argument("--out", required=True)
    p.add_argument("--n_per_branch", type=int, default=4)
    p.add_argument("--branch_cut", type=float, default=0.55, help="unit-cube gamma_1 between the branches")
    p.add_argument("--t_max", type=float, default=2.0)
    p.add_argument("--n_t", type=int, default=201)
    p.add_argument("--seed", type=int, default=3)
    p.add_argument("--emulators", nargs="*", default=None,
                   help="also evaluate these emulators along the same rays (their own inputs, from the same "
                        "parameters): figure rays_compare.png")
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from cup1d.inference import Analysis
    from cup1d.emulator.hull import in_hull
    from cup1d.utils.batch import row

    chain_dir = Path(a.chain)
    res = np.load(chain_dir / "sampler_results.npy", allow_pickle=True).item()
    names = list(res["parameter_names"])
    chain = np.load(chain_dir / "chain.npy", mmap_mode="r")
    derived = np.load(chain_dir / "derived.npz")
    flat = np.asarray(chain).reshape(-1, len(names))
    star = np.asarray(derived["Delta2_star"]).reshape(-1)
    g1 = flat[:, names.index("gamma_1")]
    rng = np.random.default_rng(a.seed)
    picks = []
    for branch, sel in (("main (high gamma_1)", g1 >= a.branch_cut), ("low gamma_1 (upper blob)", g1 < a.branch_cut)):
        idx = rng.choice(np.flatnonzero(sel), a.n_per_branch, replace=False)
        picks += [(branch, int(i)) for i in idx]
        print(f"{branch}: {sel.mean():.2f} of the samples, Delta2_star median {np.median(star[sel]):.3f} (blinded)")

    an = Analysis.from_results(str(chain_dir / "sampler_results.npy"))
    fit, like = an.fitter, an.fitter.like
    theory = like.theory
    emulator = theory.emulator
    domain = theory.training_domain
    zs = np.asarray(derived["z"], float)
    from cup1d.emulator.hull import TrainingDomain
    # the training hull without hull_extend (same margin): beyond it the emulator extrapolates
    strict = TrainingDomain(getattr(theory, "hull_suite", emulator.suite), zs, margin=theory.hull_margin, reject=True,
                            points=theory.hc_points)
    centre = {name: float(par["value"]) for name, par in like.free_params.items()}  # fiducial: mpg_central IGM
    moving = [n for n in names if n.split("_")[0] in ("As", "ns") or n.rsplit("_", 1)[0] in EMU_PARAMS]
    t = np.linspace(0.0, a.t_max, a.n_t)
    others = {}
    if a.emulators:
        from cup1d.emulator.factory import Emulator
        for label in a.emulators:
            other = Emulator(label)
            other.set_cosmology(theory.fid_cosmo["cosmo"])
            others[label] = other

    call_c = theory.get_emulator_calls(zs, centre, return_dkms_diMpc=False)
    print("centre inside the hull at every z:", bool(domain.hull.in_hulls(domain._points(call_c))))
    rays = []
    for branch, i in picks:
        sample = fit.parameters_from_sampling_point(flat[i])
        cols = {n: np.full(len(t), sample[n]) for n in names}
        for n in moving:
            cols[n] = centre[n] + t * (sample[n] - centre[n])
        call = theory.get_emulator_calls(zs, cols, return_dkms_diMpc=False)
        cosmos = [theory.get_cosmology(row(cols, j)) for j in range(len(t))]
        inside = np.ones((len(t), len(zs)), bool)
        inside_strict = np.ones((len(t), len(zs)), bool)
        for j in range(len(t)):
            pts = domain._points({k: v[j] for k, v in call.items()})
            for proj in domain.hull.hulls:
                inside[j] &= in_hull(proj, pts[:, [proj.dim0, proj.dim1]])
            for proj in strict.hull.hulls:
                inside_strict[j] &= in_hull(proj, pts[:, [proj.dim0, proj.dim1]])
        ari = emulator.arinyo({k: np.asarray(v) for k, v in call.items()})
        kk = np.broadcast_to(np.array(K_IMPC), (len(t), len(zs), len(K_IMPC))).copy()
        p1d = emulator.p1d_Mpc(zs, kk, {k: np.asarray(v) for k, v in call.items()}, cosmologies=cosmos)
        # per-input contributions: d ln P1D/dt = sum_i (d ln P1D/d x_i) (d x_i/dt) + linear-power shape term
        inp = {k: np.asarray(v) for k, v in call.items()}
        contrib = {}
        for name in domain.hull.params:
            h = 1e-4 * np.std(theory.hc_points[:, list(domain.hull.params).index(name)])
            up, dn = dict(inp), dict(inp)
            up[name], dn[name] = inp[name] + h, inp[name] - h
            dlnp = (np.log(emulator.p1d_Mpc(zs, kk, up, cosmologies=cosmos))
                    - np.log(emulator.p1d_Mpc(zs, kk, dn, cosmologies=cosmos))) / (2 * h)
            contrib[name] = dlnp * np.gradient(inp[name], t, axis=0)[:, :, None]
        lnp_emu = {}
        for label, o in others.items():
            # the other emulator's own inputs (e.g. kF_filt_Mpc) from the same parameters
            theory.emulator = o
            try:
                inp_o = {k: np.asarray(v) for k, v in theory.get_emulator_calls(zs, cols, return_dkms_diMpc=False).items()}
            finally:
                theory.emulator = emulator
            if own_filtering(o) and "kF_filt_kms" not in theory.model_igm.models["P_model"].list_coeffs:
                # forest_mpg7a on a chain without a sampled filtering scale: kF_filt keeps the kF_filt/kF ratio
                # of mpg_central (its own z_rei), so the point stays in the narrow kF-kF_filt band of the training
                inp_o["kF_filt_Mpc"] = inp_o["kF_Mpc"] * central_filtering_ratio(theory, zs)
            lnp_emu[label] = np.log(o.p1d_Mpc(zs, kk, inp_o, cosmologies=cosmos))
        rays.append(dict(branch=branch, contrib=contrib, lnp_emu=lnp_emu, index=i, star=float(star[i]), gamma_1=float(sample["gamma_1"]),
                         inside=inside, inside_strict=inside_strict, lnp=np.log(p1d), ari={k: np.asarray(v) for k, v in ari.items()},
                         inputs={k: np.asarray(v) for k, v in call.items()}))
        ex = lambda m: [round(float(t[np.argmax(~m[:, iz])]), 2) if (~m[:, iz]).any() else None for iz in range(len(zs))]
        print(f"{branch} sample {i}: Delta2_star {star[i]:.3f}, gamma_1 {sample['gamma_1']:.3f}, "
              f"exit t per z: strict hull {ex(inside_strict)}, extended hull {ex(inside)}", flush=True)
    np.save(out / "rays.npy", dict(t=t, zs=zs, k=K_IMPC, rays=rays), allow_pickle=True)
    plots(t, zs, rays, out)
    if others:
        compare_plot(t, zs, rays, out, getattr(emulator, "label", "chain emulator"))


def own_filtering(emulator):
    """True for bundles whose training filtering scale used each simulation's own z_rei (forest_mpg7a)."""
    meta = getattr(getattr(emulator.model, "emulator", None), "metadata", None) or {}
    return dict(meta).get("filtering", {}).get("z_reion") == "own"


def central_filtering_ratio(theory, zs):
    """kF_filt/kF of mpg_central (own z_rei, ForestFlow data/mpg_filtering_histories.npy) at ``zs``."""
    from cup1d.models.igm.model_igm import _add_filtering_histories
    central = {"mpg_central": dict(theory.model_igm.igm_hist_mpg["mpg_central"])}
    _add_filtering_histories(central)
    c = central["mpg_central"]
    o = np.argsort(c["z"])
    return np.interp(zs, c["z"][o], (c["kF_filt_kms"] / c["kF_kms"])[o])


def plots(t, zs, rays, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("viridis")
    col = lambda iz: cmap(iz / (len(zs) - 1))

    def line(ax, y, r, iz, c, **kw):
        # solid: inside the training hull; dashed: only inside the hull_extend region; dotted: outside both
        state = np.where(r["inside_strict"][:, iz], 0, np.where(r["inside"][:, iz], 1, 2))
        for st, ls, lw in ((0, "-", 1.4), (1, "--", 1.4), (2, ":", 2.0)):
            m = state == st
            mm = m.copy()
            mm[1:] |= m[:-1]  # join the segments
            ax.plot(t, np.where(mm, y, np.nan), color=c, lw=lw, ls=ls, **kw)

    for n, r in enumerate(rays):
        fig, axes = plt.subplots(3, 4, figsize=(16, 10), sharex=True)
        for ik, k in enumerate(K_IMPC):
            for iz in range(len(zs)):
                y = r["lnp"][:, iz, ik]
                line(axes[0, ik], y - y[0], r, iz, col(iz))
                line(axes[1, ik], np.gradient(y, t), r, iz, col(iz))
            axes[0, ik].set_title(f"k = {k} /Mpc")
        axes[0, 0].set_ylabel("ln P1D(t) - ln P1D(0)")
        axes[1, 0].set_ylabel("d ln P1D / dt")
        for ia, name in enumerate(("bias", "bias_eta", "q1", "kp")):
            ax = axes[2, ia]
            for iz in range(len(zs)):
                y = np.log(np.abs(r["ari"][name][:, iz]))
                line(ax, np.gradient(y, t), r, iz, col(iz))
            ax.set_title(f"d ln|{name}| / dt")
            ax.set_xlabel("t (0: centre, 1: posterior sample)")
        for ax in axes.ravel():
            ax.axvline(1.0, color="k", lw=0.6, ls=":")
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(zs[0], zs[-1]))
        fig.colorbar(sm, ax=axes, label="z", shrink=0.6)
        fig.suptitle(f"{r['branch']}: sample {r['index']}, Delta2_star {r['star']:.3f} (blinded), "
                     f"gamma_1 {r['gamma_1']:.2f}; dashed: outside the training hull (hull_extend region), dotted: outside both")
        fig.savefig(out / f"ray_{n:02d}.png", dpi=110)
        plt.close(fig)

    # per-input decomposition at z = 3.0, k = 1 and 4 /Mpc
    iz = int(np.argmin(abs(zs - 3.0)))
    fig, axes = plt.subplots(2, len(rays), figsize=(3.2 * len(rays), 6.5), sharex=True)
    for n, r in enumerate(rays):
        for row_i, ik in enumerate((1, 3)):
            ax = axes[row_i, n]
            total = np.gradient(r["lnp"][:, iz, ik], t)
            ax.plot(t, total, "k", lw=2, label="total")
            for j, (name, c) in enumerate(r["contrib"].items()):
                ax.plot(t, c[:, iz, ik], color=f"C{j}", lw=1.2, label=name)
            ax.axvline(1.0, color="k", lw=0.6, ls=":")
            out_s = ~r["inside_strict"][:, iz]
            if out_s.any():
                ax.axvspan(t[np.argmax(out_s)], t[-1], color="0.85", zorder=0)
            ax.set_title(f"{'main' if r['branch'].startswith('main') else 'upper'} {r['index']}, k={K_IMPC[ik]}", fontsize=9)
        axes[1, n].set_xlabel("t")
    axes[0, 0].set_ylabel("d ln P1D / dt, z = 3.0")
    axes[1, 0].set_ylabel("d ln P1D / dt, z = 3.0")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Contributions (d ln P1D / d input) x (d input / dt) at z = 3.0; grey: outside the training hull")
    fig.tight_layout()
    fig.savefig(out / "rays_decomposition_z3.png", dpi=110)
    plt.close(fig)

    # summary: d ln P1D/dt at k = 2 /Mpc, three redshifts, all rays
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True)
    for col_i, zt in enumerate((2.2, 3.0, 4.0)):
        iz = int(np.argmin(abs(zs - zt)))
        for r in rays:
            c = "C0" if r["branch"].startswith("main") else "C3"
            for row_i, ik in enumerate((1, 3)):
                y = np.gradient(r["lnp"][:, iz, ik], t)
                line(axes[row_i, col_i], y, r, iz, c)
                axes[row_i, col_i].set_title(f"z = {zs[iz]:.1f}, k = {K_IMPC[ik]} /Mpc")
        for ax in axes[:, col_i]:
            ax.axvline(1.0, color="k", lw=0.6, ls=":")
        axes[1, col_i].set_xlabel("t (0: centre, 1: posterior sample)")
    axes[0, 0].set_ylabel("d ln P1D / dt")
    axes[1, 0].set_ylabel("d ln P1D / dt")
    from matplotlib.lines import Line2D
    axes[0, 0].legend([Line2D([], [], color="C0"), Line2D([], [], color="C3"), Line2D([], [], color="k", ls="--"),
                       Line2D([], [], color="k", ls=":", lw=2)],
                      ["main blob (high gamma_1)", "upper blob (low gamma_1)", "outside the training hull",
                       "outside the extended hull too"], fontsize=8)
    fig.suptitle("Directional derivative of the emulator P1D along rays from the centre to posterior samples")
    fig.tight_layout()
    fig.savefig(out / "rays_summary.png", dpi=110)
    plt.close(fig)
    json.dump({"n_rays": len(rays)}, open(out / "done.json", "w"))


def compare_plot(t, zs, rays, out, own):
    """d ln P1D / dt along each ray for the chain's emulator and the --emulators (one column per ray)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    panels = ((3.0, 1), (3.0, 3), (2.2, 3), (4.0, 3))
    fig, axes = plt.subplots(len(panels), len(rays), figsize=(2.9 * len(rays), 2.5 * len(panels)), sharex=True)
    for n, r in enumerate(rays):
        curves = {own: r["lnp"], **r["lnp_emu"]}
        for row_i, (zt, ik) in enumerate(panels):
            iz = int(np.argmin(abs(zs - zt)))
            ax = axes[row_i, n]
            for j, (label, lnp) in enumerate(curves.items()):
                ax.plot(t, np.gradient(lnp[:, iz, ik], t), color=f"C{j}", lw=1.3, label=label)
            out_s = ~r["inside_strict"][:, iz]
            if out_s.any():
                ax.axvspan(t[np.argmax(out_s)], t[-1], color="0.88", zorder=0)
            ax.axvline(1.0, color="k", lw=0.6, ls=":")
            ax.set_title(f"{'main' if r['branch'].startswith('main') else 'low-g1'} {r['index']}: z={zs[iz]:.1f} k={K_IMPC[ik]}",
                         fontsize=8)
        axes[-1, n].set_xlabel("t")
    for row_i in range(len(panels)):
        axes[row_i, 0].set_ylabel("d ln P1D / dt")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("Emulators along the same rays (grey: outside the training hull without hull_extend)")
    fig.tight_layout()
    fig.savefig(out / "rays_compare.png", dpi=100)
    plt.close(fig)
    json.dump(smoothness(t, rays, own), open(out / "smoothness.json", "w"), indent=1)


def smoothness(t, rays, own):
    """Curvature of ln P1D along the rays, per emulator: the median (over rays, redshifts and k) of
    max |d2 ln P1D / dt2| within t <= 1 (out to the posterior sample) and 1 < t <= t_max (beyond it)."""
    res = {}
    labels = [own] + list(rays[0]["lnp_emu"])
    for label in labels:
        inner, outer = [], []
        for r in rays:
            lnp = r["lnp"] if label == own else r["lnp_emu"][label]
            d2 = np.abs(np.gradient(np.gradient(lnp, t, axis=0), t, axis=0))
            inner.append(d2[t <= 1].max(axis=0).ravel())
            outer.append(d2[t > 1].max(axis=0).ravel())
        inner, outer = np.concatenate(inner), np.concatenate(outer)
        res[label] = {"median_max_d2_t_le_1": float(np.median(inner)), "p90_max_d2_t_le_1": float(np.percentile(inner, 90)),
                      "median_max_d2_t_gt_1": float(np.median(outer)), "p90_max_d2_t_gt_1": float(np.percentile(outer, 90))}
    return res


if __name__ == "__main__":
    main()
