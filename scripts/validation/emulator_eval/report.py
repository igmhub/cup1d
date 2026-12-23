"""Results page of one emulator idea against the references (forest_mpg_gp, forest_mpg7), from saved outputs only.

    python scripts/validation/emulator_eval/report.py <label> --title "..." --idea "one paragraph" \
        [--refs forest_mpg_gp forest_mpg7] [--out $SCRATCH/emulator_eval] [--html <file>]

Reads <out>/<label>/{accuracy.json, accuracy.npz, minimizers.json, rays_*/smoothness.json, rays_*/rays_compare.png}
for the label and every reference (whatever exists) and writes a self-contained HTML (figures embedded, < ~1 MB),
by default cup1d/docs/reports/<date>_emulator_<label>.html. Re-running after a retrain refreshes everything.
"""
import argparse
import base64
import datetime
import html
import io
import json
from pathlib import Path

import numpy as np

CUP1D = Path(__file__).resolve().parents[3]
K_RANGES = ("k 0.1-1", "k 1-3", "k 3-5.5")
COLORS = {"forest_mpg_gp": "#8a8f98", "forest_mpg7": "#3b6fb6"}


def load(out, label):
    d = out / label
    r = {"label": label}
    for name in ("accuracy", "minimizers", "derivatives", "extrapolation", "blob_profile"):
        if (d / f"{name}.json").exists():
            r[name] = json.load(open(d / f"{name}.json"))
    if (d / "accuracy.npz").exists():
        r["arrays"] = dict(np.load(d / "accuracy.npz"))
    if (d / "extrapolation.npz").exists():
        r["extrap"] = dict(np.load(d / "extrapolation.npz"))
    if (d / "derivatives.npz").exists():
        r["deriv"] = dict(np.load(d / "derivatives.npz"))
    r["rays"] = {}
    for sub in sorted(d.glob("rays_*")):
        if (sub / "smoothness.json").exists():
            r["rays"][sub.name[5:]] = {"smooth": json.load(open(sub / "smoothness.json")), "png": sub / "rays_compare.png"}
    return r


def img(fig_or_path, width=1500):
    from PIL import Image
    buf = io.BytesIO()
    if isinstance(fig_or_path, Path):
        im = Image.open(fig_or_path).convert("RGB")
    else:
        b = io.BytesIO()
        fig_or_path.savefig(b, format="png", dpi=110, bbox_inches="tight")
        b.seek(0)
        im = Image.open(b).convert("RGB")
    if im.width > width:
        im = im.resize((width, int(im.height * width / im.width)), Image.LANCZOS)
    im.save(buf, format="JPEG", quality=72, optimize=True)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}" alt="">'


def color(label, labels):
    return COLORS.get(label, "#c4572a" if label == labels[-1] else "#4f9a5f")


def accuracy_figure(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [r["label"] for r in results]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    # l1O: per-simulation rms at k 1-5.5, sorted
    ax = axes[0]
    for r in results:
        if "arrays" not in r:
            continue
        a = r["arrays"]
        k, rel, m = a["l1o_k"], a["l1o_rel"], a["l1o_mask"]
        sel = (k >= 1) & (k < 5.5)
        per = np.sort([100 * np.sqrt(np.mean(rel[i][m[i]][:, sel] ** 2)) for i in range(len(rel))])
        ax.plot(np.arange(len(per)), per, "o-", ms=3, color=color(r["label"], labels), label=r["label"])
    ax.set_yscale("log"); ax.set_xlabel("hypercube simulation (sorted)"); ax.set_ylabel("rms error, k 1-5.5 (%)")
    ax.set_title("Leave-one-out, per simulation"); ax.legend(fontsize=8)
    for ax, sim in zip(axes[1:], ("mpg_seed", "mpg_reio")):
        for r in results:
            if "arrays" not in r:
                continue
            a = r["arrays"]
            rel, k = a[f"{sim}_rel"], a[f"{sim}_k"]
            ax.plot(k, 100 * np.sqrt(np.mean(rel ** 2, axis=0)), color=color(r["label"], labels), label=r["label"])
        ax.set_xscale("log"); ax.set_xlabel("k (1/Mpc)"); ax.set_ylabel("rms over z (%)"); ax.set_title(sim)
        ax.axvspan(1, 5.5, color="0.95", zorder=0)
    fig.tight_layout()
    return fig


def derivative_figure(results, names, z_show=3.0):
    """d ln P1D / d u against k at z_show: mpg_central (line) and the 16-84% range over the hypercube (band)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [r["label"] for r in results]
    fig, axes = plt.subplots(1, len(names), figsize=(2.6 * len(names), 2.9), sharex=True)
    for ax, n in zip(np.atleast_1d(axes), names):
        for r in results:
            dv = r.get("deriv")
            if dv is None or f"d_{n}" not in dv:
                continue
            k, z, sim, hyp = dv["k"], dv["z"], dv["sim"], dv["hyper"]
            zz = z[np.argmin(abs(z - z_show))]
            m = hyp & np.isclose(z, zz)
            d = dv[f"d_{n}"]
            col = color(r["label"], labels)
            lo, hi = np.percentile(d[m], [16, 84], axis=0)
            ax.fill_between(k, lo, hi, color=col, alpha=0.18, lw=0)
            c = (sim == "mpg_central") & np.isclose(z, zz)
            ax.plot(k, d[c][0], color=col, lw=1.4, label=r["label"])
        ax.set_xscale("log"); ax.set_title(n, fontsize=9); ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xlabel("k (1/Mpc)")
    np.atleast_1d(axes)[0].set_ylabel(f"d ln P1D / d u  (z = {z_show:g})")
    np.atleast_1d(axes)[0].legend(fontsize=7)
    fig.tight_layout()
    return fig


def extrapolation_figure(results):
    """Held-out P1D error (k 1-3) against the distance outside the hull of the kept simulations."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels = [r["label"] for r in results]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=False)
    for ax, band in zip(axes, ("k 1-3", "k 3-5.5")):
        for r in results:
            e = r.get("extrap")
            if e is None:
                continue
            col = color(r["label"], labels)
            single = np.char.startswith(e["set"].astype(str), "single")
            ax.scatter(e["distance"][single], e[band][single], s=7, color=col, alpha=0.35, marker="o")
            ax.scatter(e["distance"][~single], e[band][~single], s=9, color=col, alpha=0.6, marker="^")
            edges = np.array([0, 1e-9, 0.25, 0.5, 1.0, 2.0, 4.0])
            mid, med = [], []
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (e["distance"] >= lo) & (e["distance"] < hi) if lo > 0 else e["distance"] <= 1e-9
                if m.sum() >= 3:
                    mid.append(np.median(e["distance"][m])); med.append(np.median(e[band][m]))
            ax.plot(mid, med, "-", color=col, lw=2, label=r["label"])
        ax.set_yscale("log"); ax.set_xlabel("distance outside the hull of the kept simulations (training sd)")
        ax.set_ylabel(f"held-out rms P1D error, {band} (%)")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    return fig


def table(head, rows):
    h = "".join(f"<th>{html.escape(c)}</th>" for c in head)
    body = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows)
    return f'<div class="tw"><table><thead><tr>{h}</tr></thead><tbody>{body}</tbody></table></div>'


def better(v, ref, lower=True):
    if v is None or ref is None:
        return ""
    good = v < ref if lower else v > ref
    return ' class="good"' if good else ' class="bad"'


def cell(v, fmt="{:.2f}", ref=None, lower=True):
    if v is None:
        return "—"
    s = fmt.format(v)
    return f"<span{better(v, ref, lower)}>{s}</span>"


def build(label, refs, out, title, idea, notes="", figures=()):
    results = [load(out, x) for x in refs + [label]]
    base = results[0]  # forest_mpg_gp: the colour reference
    labels = [r["label"] for r in results]
    parts = []
    # accuracy table
    rows = []
    for r in results:
        acc = r.get("accuracy")
        if not acc:
            rows.append([r["label"]] + ["—"] * 6); continue
        bacc = base.get("accuracy", {})
        row = [f"<b>{r['label']}</b>"]
        for kr in K_RANGES:
            v = acc["l1o"][kr]
            ref = bacc.get("l1o", {}).get(kr, {})
            row.append(f"{cell(v['median'], ref=ref.get('median'))} / {cell(v['p84'], ref=ref.get('p84'))} / "
                       f"{cell(v['max'], ref=ref.get('max'))}")
        for sim in ("mpg_seed", "mpg_reio"):
            row.append(" / ".join(cell(acc[sim][kr], ref=bacc.get(sim, {}).get(kr)) for kr in K_RANGES[1:]))
        rows.append(row[:6])
    parts.append("<h2>1. P1D accuracy</h2><p>Error of the emulator P1D against the P1D of the Arinyo fit of each "
                 "snapshot (rms, %). Leave-one-out: median / 84th percentile / max over the 30 hypercube simulations; "
                 "mpg_seed and mpg_reio (never in training): k 1-3 / 3-5.5. Green: better than forest_mpg_gp.</p>")
    parts.append(table(["emulator", "L1O k 0.1-1", "L1O k 1-3", "L1O k 3-5.5", "mpg_seed", "mpg_reio"], rows))
    if any("arrays" in r for r in results):
        parts.append(img(accuracy_figure(results)))
    # derivatives
    if any("derivatives" in r for r in results):
        names = list(dict.fromkeys(n for r in results if "derivatives" in r for n in r["derivatives"]["spread"]))
        rows = []
        for r in results:
            dv = r.get("derivatives")
            if not dv:
                continue
            row = [f"<b>{r['label']}</b>"]
            for n in names:
                s = dv["spread"].get(n)
                row.append("—" if s is None else f"{s['k1']:.2f} / {s['k3']:.2f}")
            for n in ("Delta2_p", "n_p"):
                q = dv["igm_r2"].get(n)
                row.append("—" if q is None else f"{q['k1']:.2f} / {q['k3']:.2f}")
            rows.append(row)
        parts.append("<h2>2. Derivatives across the training space</h2><p>d ln P1D / d u, u = each input in units of "
                     "its training sd, at every snapshot. <b>Spread</b>: sd over the hypercube snapshots at fixed z "
                     "divided by the rms derivative (median over z), at k = 1 / 3 /Mpc; small means nearly universal. "
                     "<b>IGM R²</b>: how much of the cosmology derivative is explained linearly by the IGM inputs "
                     "(mF, sigT, gamma, kF). Delta2_p: total derivative (input and linear power together); n_p: emulator "
                     "part only.</p>")
        parts.append(table(["emulator"] + [f"spread {n}" for n in names] + ["IGM R² Delta2_p", "IGM R² n_p"], rows))
        parts.append(img(derivative_figure(results, names)))
    # smoothness
    chains = sorted({c for r in results for c in r["rays"]})
    if chains:
        parts.append("<h2>3. Derivatives along rays</h2><p>Rays from the mpg_central IGM and fiducial cosmology to "
                     "posterior samples of each DR1+hires chain, out to twice the distance (t = 2). Curvature score: "
                     "median over rays, redshifts and k of max |d² ln P1D / dt²| within t ≤ 1 and beyond (lower is "
                     "smoother). Grey in the figures: outside the training hull.</p>")
        rows = []
        for c in chains:
            sm = next((r["rays"][c]["smooth"] for r in results if c in r["rays"]), {})
            for lab in labels:
                if lab in sm:
                    s = sm[lab]; b = sm.get(labels[0], {})
                    rows.append([c, lab, cell(s["median_max_d2_t_le_1"], "{:.3f}", b.get("median_max_d2_t_le_1")),
                                 cell(s["median_max_d2_t_gt_1"], "{:.3f}", b.get("median_max_d2_t_gt_1")),
                                 cell(s["p90_max_d2_t_gt_1"], "{:.3f}", b.get("p90_max_d2_t_gt_1"))])
        parts.append(table(["posterior", "emulator", "median, t ≤ 1", "median, t > 1", "90th pct, t > 1"], rows))
        for c in chains:
            png = next((r["rays"][c]["png"] for r in results[::-1] if c in r["rays"] and r["rays"][c]["png"].exists()), None)
            if png:
                parts.append(f"<h3>Rays to the {html.escape(c)} posterior</h3>" + img(png, 1600))
    # extrapolation
    if any(r.get("extrapolation") for r in results):
        parts.append("<h2>Extrapolation outside the training hull</h2><p>Held-out simulations (each alone, and blocks "
                     "of the 3 lowest / 3 highest of every input, refitted with fixed hyperparameters): median rms P1D "
                     "error against the distance of their snapshots outside the hull of the kept simulations (max over "
                     "2D projections, training sd). forest_mpg_gp: single hold-outs only (sklearn, not refitted). "
                     "Circles: singles; triangles: blocks; lines: medians.</p>")
        bins = ["inside", "0-0.25", "0.25-0.5", "0.5-1", "1-2"]
        rows = []
        for r in results:
            ex = r.get("extrapolation")
            if not ex:
                continue
            row = [f"<b>{r['label']}</b>"]
            for b in bins:
                v = ex["bins"].get(b, {})
                row.append("—" if not v.get("n") else f"{v['k 1-3']:.2f} / {v['k 3-5.5']:.2f} <small>(n {v['n']})</small>")
            rows.append(row)
        parts.append(table(["emulator"] + [f"d {b}" for b in bins], rows))
        parts.append(img(extrapolation_figure(results)))
    # blob profile
    bp = next((r["blob_profile"] for r in results[::-1] if r.get("blob_profile")), None)
    if bp:
        blob = np.array(bp["blob"])
        parts.append("<h2>Second blob: profile χ² at forest_mpg_gp posterior samples</h2><p>Samples of the forest_mpg_gp "
                     "DR1+hires chain (main blob and second blob, γ₁ cube &lt; 0.45); at each, the cosmology is held "
                     "fixed and every other parameter re-minimized, with forest_mpg_gp's covariance for every emulator. "
                     "Positive Δ = the second blob is disfavoured.</p>")
        rows = []
        for lab, chi in bp["chi2"].items():
            chi = np.array(chi)
            rows.append([f"<b>{lab}</b>", f"{chi[blob == 0].min():.2f}", f"{chi[blob == 1].min():.2f}",
                         f"{chi[blob == 1].min() - chi[blob == 0].min():+.2f}"])
        parts.append(table(["emulator", "min χ², main blob", "min χ², second blob", "Δ (second − main)"], rows))
        png = out / label / "blob_profile.png"
        if png.exists():
            parts.append(img(png, 1100))
    # minimizers
    parts.append("<h2>4. Best fits (minimizer)</h2><p>DR1+hires: χ² with the emulator's own covariance and with "
                 "forest_mpg_gp's (the common-covariance χ² decides); 802 points. Mocks: χ², and the shift of the "
                 "best fit from the truth in units of the exact-Hessian σ (σ in brackets).</p>")
    rows = []
    bm = base.get("minimizers", {})
    for r in results:
        m = r.get("minimizers", {})
        g = lambda run, key: m.get(run, {}).get(key)
        dcov = g("data_covgp", "chi2") if r["label"] != "forest_mpg_gp" else g("data", "chi2")
        bcov = bm.get("data", {}).get("chi2")
        row = [f"<b>{r['label']}</b>", cell(g("data", "chi2")), cell(dcov, ref=bcov if r["label"] != "forest_mpg_gp" else None)]
        for sim in ("mpg_central", "mpg_seed", "mpg_reio"):
            s = m.get(sim, {})
            if not s:
                row.append("—"); continue
            sh = lambda n: (f"{s['shift_' + n]:+.2f} ({s['sigma_' + n]:.3f})" if "shift_" + n in s else "—")
            row.append(f"χ² {s.get('chi2', float('nan')):.2f}<br>Δ²★ {sh('Delta2_star')}<br>n★ {sh('n_star')}")
        rows.append(row)
    parts.append(table(["emulator", "DR1+hires χ² (own cov)", "DR1+hires χ² (forest_mpg_gp cov)", "mpg_central",
                        "mpg_seed", "mpg_reio"], rows))
    for i, (caption, path) in enumerate(figures):
        if i == 0:
            parts.append("<h2>5. DR1+hires posteriors</h2>")
        parts.append(f"<h3>{html.escape(caption)}</h3>" + img(Path(path), 1300))
    today = datetime.date.today().isoformat()
    css = """
:root{--bg:#fbfaf7;--fg:#1d2228;--muted:#5d6673;--line:#dcd8cf;--good:#2f7a43;--bad:#b0412e;--card:#fff}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#15181c;--fg:#e6e3dc;--muted:#9aa3ae;--line:#333a42;--good:#6cc285;--bad:#ec8a73;--card:#1c2026;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#15181c;--fg:#e6e3dc;--muted:#9aa3ae;--line:#333a42;--good:#6cc285;--bad:#ec8a73;--card:#1c2026;color-scheme:dark}
body{background:var(--bg);color:var(--fg);font:15px/1.55 Georgia,'Iowan Old Style',serif}
main{max-width:1180px;margin:0 auto;padding-block:28px 60px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px))}
h1{font-size:1.7rem;margin:0 0 4px}h2{font-size:1.2rem;margin-top:2.2em;border-bottom:1px solid var(--line);padding-bottom:4px}
h3{font-size:1rem;color:var(--muted)}p{max-width:75ch}.meta{color:var(--muted);font-size:.9rem}
.tw{overflow-x:auto}table{border-collapse:collapse;font:13px/1.4 ui-monospace,Menlo,monospace;background:var(--card)}
th,td{border:1px solid var(--line);padding:6px 9px;text-align:left;vertical-align:top}th{font-weight:600}
.good{color:var(--good);font-weight:600}.bad{color:var(--bad)}img{max-width:100%;height:auto;display:block;margin:14px 0;border:1px solid var(--line)}
.idea{background:var(--card);border-left:3px solid var(--fg);padding:10px 14px;max-width:80ch}
"""
    doc = (f"<title>{html.escape(title)}</title>\n<meta name=\"claude:viewport-fit-sides\" content=\"cover\">"
           f"<style>{css}</style><main><h1>{html.escape(title)}</h1>"
           f"<p class=meta>{today} · emulator <code>{label}</code> against {', '.join(refs)} · built by "
           f"<code>scripts/validation/emulator_eval/report.py</code> from <code>{out}</code></p>"
           f"<div class=idea>{idea}</div>" + (f"<h2>Findings</h2>{notes}" if notes else "") + "".join(parts) + "</main>")
    return doc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--refs", nargs="*", default=["forest_mpg_gp", "forest_mpg7"])
    p.add_argument("--out", default="/pscratch/sd/j/jjchaves/emulator_eval")
    p.add_argument("--title", default=None)
    p.add_argument("--idea", default="")
    p.add_argument("--html", default=None)
    p.add_argument("--notes", default=None, help="HTML snippet file: findings, shown first")
    p.add_argument("--figure", action="append", default=[], help="caption=png, extra figure (repeatable)")
    a = p.parse_args()
    refs = [r for r in a.refs if r != a.label]
    title = a.title or f"Emulator {a.label}"
    notes = Path(a.notes).read_text() if a.notes else ""
    figures = [f.split("=", 1) for f in a.figure]
    doc = build(a.label, refs, Path(a.out), title, a.idea, notes, figures)
    path = Path(a.html) if a.html else CUP1D / f"docs/reports/{datetime.date.today().isoformat()}_emulator_{a.label}.html"
    path.write_text(doc)
    print(f"wrote {path} ({path.stat().st_size / 1e3:.0f} kB)")


if __name__ == "__main__":
    main()
