"""ForestFlow GP emulator accuracy per MPG simulation, with emphasis on small scales.

For every MPG simulation (mpg_0..mpg_29, mpg_central, mpg_seed) and every snapshot in
the DESI redshift range, evaluate the P1D of

- the full GP ``forest_mpg_gp`` (trained on mpg_0..29 + mpg_central), and
- the leave-one-out GP that held that simulation out (``l1O_<sim>.pkl``; mpg_seed is
  never in training, so the full GP is its fair test and it has no L1O),

at the simulation's own emulator inputs (Delta2_p, n_p, mF, sigT_Mpc, gamma, kF_Mpc,
cosmology), and compare with

- the measured P1D of the simulation (training post-processing ``Cabayol23_fixp3d``,
  averaged over 3 axes and 2 phases, val_scaling = 1), and
- the projection of the simulation's best-fitting Arinyo model (``arinyo_fixp3d``): the
  target the GP was trained on, so emu/fit - 1 isolates the emulator (regression) error;
  emu/meas - 1 also contains Arinyo-model mismatch and simulation noise.

k cut: k_kms <= 0.1 s/km (hires), converted with the simulation's dkms_diMpc.
Bands: low k_kms < 0.02, high 0.02-0.1, DR1-high 0.02-0.04 s/km.
Emulator chi2: residual vs the l1O emulator covariance cup1d uses
(ForestFlow data/covariance/l1O_cov_forest_mpg_gp.npy, built from the L1O emu/fit
residuals of mpg_0..29 at k < 6 /Mpc), see ``emulator_chi2``.

Run (login node, ~3 min):
    OMP_NUM_THREADS=8 python emulator_small_scales.py
Outputs in $SCRATCH/mock_failures/emulator/.
"""

import os
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import forestflow
from forestflow.archive.gadget_archive import GadgetArchive3D
from forestflow.emulator.loading import load_emulator, load_l1o_emulator
from forestflow.model.arinyo import ArinyoModel
from lace.conventions import canonicalize_unit_keys
from lace.cosmo import cosmology

OUT = Path(os.environ["SCRATCH"]) / "mock_failures" / "emulator"
OUT.mkdir(parents=True, exist_ok=True)

FIT_KEY = "arinyo_fixp3d"
ZMIN, ZMAX = 2.2, 4.3  # snapshots 2.25 .. 4.25 (DESI DR1 z bins 2.2-4.2)
KMAX_KMS = 0.1  # hires (Karacayli2022)
KMAX_KMS_DR1 = 0.04
KBAND = 0.02
KMAX_COV = 6.0  # k range of the l1O covariance (and of the Arinyo fits / GP domain)
HIGHLIGHT = ["mpg_7", "mpg_14", "mpg_26", "mpg_24", "mpg_13", "mpg_17", "mpg_18", "mpg_20"]
SIMS = [f"mpg_{i}" for i in range(30)] + ["mpg_central", "mpg_seed"]


def emulator_input(snap, labels):
    return {name: float(snap[name]) for name in labels}


def load_cov():
    path = Path(forestflow.__file__).resolve().parents[1] / "data" / "covariance" / "l1O_cov_forest_mpg_gp.npy"
    cov = canonicalize_unit_keys(np.load(path, allow_pickle=True).item())
    return cov


def main():
    archive = GadgetArchive3D(postproc="Cabayol23_fixp3d", addcentral=True)
    full = load_emulator("forest_mpg_gp")
    labels = list(full.input_labels)
    cov = load_cov()
    zz_cov, k_cov = np.asarray(cov["zz"]), np.asarray(cov["k_iMpc"])
    sig_cov = np.sqrt(np.diag(cov["cov_zk"])).reshape(len(zz_cov), len(k_cov))

    results = {}
    for isim, sim in enumerate(SIMS):
        if sim == "mpg_seed":
            snaps = archive.get_testing_data("mpg_seed")
            l1o = None
        else:
            snaps = [r for r in archive.training_data
                     if r["sim_label"] == sim and np.isclose(r["val_scaling"], 1.0)]
            l1o = load_l1o_emulator("forest_mpg_gp", isim, sim)
            assert sim not in l1o.metadata.get("groups", []), sim
        snaps = sorted([s for s in snaps if ZMIN <= s["z"] <= ZMAX], key=lambda s: s["z"])
        assert snaps, sim
        model = ArinyoModel(cosmology.Cosmology(cosmo_params_dict=snaps[0]["cosmo_params"]))
        zs = np.array([s["z"] for s in snaps])
        linear = model.linear.get_linear_theory(zs)
        res = {"z": zs, "k": [], "k_kms": [], "meas": [], "fit": [], "full": [], "l1o": [],
               "sig_cov": [], "inputs": np.array([[s[n] for n in labels] for s in snaps])}
        pred_full = full.evaluate([emulator_input(s, labels) for s in snaps])
        pred_l1o = l1o.evaluate([emulator_input(s, labels) for s in snaps]) if l1o else None
        for iz, s in enumerate(snaps):
            k_all = np.asarray(s["k_iMpc"])
            kkms = k_all / s["dkms_diMpc"]
            sel = (k_all > 0) & (kkms <= KMAX_KMS * (1 + 1e-9))
            k = k_all[sel]
            res["k"].append(k)
            res["k_kms"].append(kkms[sel])
            res["meas"].append(np.asarray(s["P1D_Mpc"])[sel])
            p = lambda par: np.squeeze(model.P1D_Mpc(linear, s["z"], k, par))
            res["fit"].append(p(s[FIT_KEY]))
            res["full"].append(p({n: float(pred_full[n][iz]) for n in full.output_labels}))
            if pred_l1o is not None:
                res["l1o"].append(p({n: float(pred_l1o[n][iz]) for n in l1o.output_labels}))
            # relative emulator sigma (diag of cup1d's l1O cov), NaN beyond its k range
            jz = np.argmin(np.abs(zz_cov - s["z"]))
            res["sig_cov"].append(np.interp(k, k_cov, sig_cov[jz], right=np.nan))
        results[sim] = res
        print(sim, len(snaps), "snapshots", f"k_Mpc max {max(r[-1] for r in res['k']):.2f}", flush=True)
    return results, cov


def summarise(results, cov):
    """Per-sim numbers. Residual kinds: emulator (full / l1o) vs measured or vs fit."""
    # rms of the L1O emu/fit residual over the 30 hypercube sims, per (z, k) on a common grid:
    # fallback normalisation beyond the covariance k range is not needed (chi2 uses k<6 only)
    rows = {}
    for sim, res in results.items():
        row = {}
        for emu in ("full", "l1o"):
            if not res[emu]:
                continue
            for ref in ("meas", "fit"):
                rr = [e / m - 1 for e, m in zip(res[emu], res[ref])]
                kk = res["k_kms"]
                kM = res["k"]
                bands = {
                    "low": [kv < KBAND for kv in kk],
                    "high": [(kv >= KBAND) & (kv <= KMAX_KMS) for kv in kk],
                    "dr1high": [(kv >= KBAND) & (kv <= KMAX_KMS_DR1) for kv in kk],
                    "dr1": [kv <= KMAX_KMS_DR1 for kv in kk],
                    "high6": [(kv >= KBAND) & (kv <= KMAX_KMS) & (km < KMAX_COV) for kv, km in zip(kk, kM)],
                    "beyond6": [(kv <= KMAX_KMS) & (km >= KMAX_COV) for kv, km in zip(kk, kM)],
                }
                for bname, msk in bands.items():
                    vals = np.concatenate([r[m] for r, m in zip(rr, msk)])
                    if vals.size == 0:
                        continue
                    row[f"{emu}_{ref}_{bname}_rms"] = np.sqrt(np.mean(vals ** 2))
                    row[f"{emu}_{ref}_{bname}_max"] = np.max(np.abs(vals))
                    # band mean per z: coherence in z
                    means = np.array([np.mean(r[m]) for r, m in zip(rr, msk)])
                    row[f"{emu}_{ref}_{bname}_zmean"] = means
                    row[f"{emu}_{ref}_{bname}_samesign"] = max((means > 0).sum(), (means < 0).sum()) / len(means)
                # emulator chi2 against the l1O covariance (diagonal), k < 6 /Mpc, k_kms<=0.1 and <=0.04
                for cut, kmx in (("hires", KMAX_KMS), ("dr1", KMAX_KMS_DR1)):
                    chi2, npt = 0.0, 0
                    for r, s, kv, km in zip(rr, res["sig_cov"], kk, kM):
                        m = (kv <= kmx) & (km < KMAX_COV) & np.isfinite(s)
                        chi2 += np.sum((r[m] / s[m]) ** 2)
                        npt += m.sum()
                    row[f"{emu}_{ref}_chi2diag_{cut}"] = chi2
                    row[f"{emu}_{ref}_npt_{cut}"] = npt
        # fit vs measured (Arinyo-model + noise floor)
        rr = [f / m - 1 for f, m in zip(res["fit"], res["meas"])]
        hi = np.concatenate([r[kv >= KBAND] for r, kv in zip(rr, res["k_kms"])])
        lo = np.concatenate([r[kv < KBAND] for r, kv in zip(rr, res["k_kms"])])
        row["fit_meas_low_rms"] = np.sqrt(np.mean(lo ** 2))
        row["fit_meas_high_rms"] = np.sqrt(np.mean(hi ** 2))
        row["kMpc_max"] = np.array([k[-1] for k in res["k"]])
        rows[sim] = row
    rows = band_chi2(results, rows, cov)
    return rows


def band_chi2(results, rows, cov):
    """chi2 of the L1O band-mean residual (emu/fit and emu/meas), 2 bands x n_z, block-diag in z.

    The band-mean covariance is the projection of cup1d's l1O cov_zk on each sim's k bins
    (k < 6 /Mpc). Full (z,k) covariance has rank 29 (30 sims) and cannot be inverted on the
    ~600 (z,k) points, hence the band compression.
    """
    zz_cov, k_cov = np.asarray(cov["zz"]), np.asarray(cov["k_iMpc"])
    nk = len(k_cov)
    C = np.asarray(cov["cov_zk"])
    for sim, res in results.items():
        if not res["l1o"]:
            emus = ["full"]
        else:
            emus = ["full", "l1o"]
        for emu in emus:
            for ref in ("meas", "fit"):
                for cut, kmx in (("hires", KMAX_KMS), ("dr1", KMAX_KMS_DR1)):
                    W_rows, r_vec, idx_z = [], [], []
                    for iz, (z, k, kv) in enumerate(zip(res["z"], res["k"], res["k_kms"])):
                        jz = np.argmin(np.abs(zz_cov - z))
                        r = res[emu][iz] / res[ref][iz] - 1
                        for m in (kv < KBAND, (kv >= KBAND) & (kv <= kmx)):
                            m = m & (k < KMAX_COV)
                            jk = np.searchsorted(k_cov, k[m] - 1e-6)
                            w = np.zeros(len(zz_cov) * nk)
                            w[jz * nk + jk] = 1.0 / m.sum()
                            W_rows.append(w)
                            r_vec.append(np.mean(r[m]))
                    W = np.array(W_rows)
                    Cb = W @ C @ W.T
                    r_vec = np.array(r_vec)
                    rows[sim][f"{emu}_{ref}_chi2band_{cut}"] = float(r_vec @ np.linalg.solve(Cb, r_vec))
                    rows[sim][f"{emu}_{ref}_nband_{cut}"] = len(r_vec)
    return rows


def plot_residuals(results, fname):
    targets = [2.25, 3.0, 4.0]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharex=True, sharey="row")
    colours = {s: f"C{i}" for i, s in enumerate(HIGHLIGHT)}
    for col, zt in enumerate(targets):
        for row, ref in enumerate(("meas", "fit")):
            ax = axes[row, col]
            for sim, res in results.items():
                emu = "l1o" if res["l1o"] else "full"
                iz = np.argmin(np.abs(res["z"] - zt))
                r = res[emu][iz] / res[ref][iz] - 1
                if sim in HIGHLIGHT:
                    ax.plot(res["k"][iz], r, color=colours[sim], lw=1.6, label=sim, zorder=3)
                elif sim == "mpg_seed":
                    ax.plot(res["k"][iz], r, color="k", lw=1.4, ls="--", label="mpg_seed (full GP)", zorder=2)
                else:
                    ax.plot(res["k"][iz], r, color="0.65", lw=0.8, zorder=1)
            dk = results["mpg_0"]
            iz = np.argmin(np.abs(dk["z"] - zt))
            M = dk["k"][iz][1] / dk["k_kms"][iz][1]
            for kk, ls in ((KBAND, ":"), (KMAX_KMS_DR1, "--"), (KMAX_KMS, "-")):
                ax.axvline(kk * M, color="k", ls=ls, lw=0.7)
            ax.axvline(KMAX_COV, color="r", ls="-.", lw=0.7)
            ax.axhspan(-0.01, 0.01, color="0.85", zorder=0)
            ax.axhline(0, color="k", lw=0.5)
            ax.set_title(f"z = {results['mpg_0']['z'][iz]:.2f}" + (" (vs measured)" if ref == "meas" else " (vs Arinyo fit)"))
            ax.grid(alpha=0.3)
        axes[1, col].set_xlabel(r"$k_\parallel$ [1/Mpc]  (vertical: 0.02, 0.04, 0.1 s/km for mpg_0; red 6/Mpc)")
    axes[0, 0].set_ylabel("L1O emu / measured - 1")
    axes[1, 0].set_ylabel("L1O emu / Arinyo fit - 1")
    axes[0, 0].set_ylim(-0.12, 0.12)
    axes[1, 0].set_ylim(-0.08, 0.08)
    axes[0, 2].legend(fontsize=7, ncol=2)
    fig.suptitle("forest_mpg_gp leave-one-out P1D residuals (grey: other hypercube sims + central)")
    fig.tight_layout()
    fig.savefig(fname, dpi=110)
    plt.close(fig)


def plot_bars(rows, fname):
    sims = list(rows)
    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    x = np.arange(len(sims))
    for ax, ref in zip(axes, ("meas", "fit")):
        hi = [rows[s].get(f"l1o_{ref}_high_rms", rows[s][f"full_{ref}_high_rms"]) for s in sims]
        lo = [rows[s].get(f"l1o_{ref}_low_rms", rows[s][f"full_{ref}_low_rms"]) for s in sims]
        fh = [rows[s][f"full_{ref}_high_rms"] for s in sims]
        cols = ["C3" if s in HIGHLIGHT else "C0" for s in sims]
        ax.bar(x - 0.2, hi, width=0.4, color=cols, label="L1O high-k (0.02-0.1 s/km)")
        ax.bar(x + 0.2, lo, width=0.4, color=cols, alpha=0.4, label="L1O low-k (<0.02 s/km)")
        ax.plot(x - 0.2, fh, "k_", ms=10, label="full GP high-k")
        ax.set_ylabel(f"rms emu/{ref} - 1")
        ax.grid(alpha=0.3, axis="y")
        ax.legend(fontsize=8)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(sims, rotation=70, fontsize=8)
    axes[0].set_title("Per-sim rms P1D residual, z = 2.25-4.25 (red = sims with largest cup1d mock biases; seed: full GP)")
    fig.tight_layout()
    fig.savefig(fname, dpi=110)
    plt.close(fig)


def print_table(rows):
    hdr = ("sim", "lo full", "lo L1O", "hi full", "hi L1O", "max hi L1O", "hiDR1 L1O",
           "sgn hi", "sgn lo", "fit/meas hi", "chi2d/N", "chi2band(DR1)", "chi2band(hires)")
    print(" | ".join(hdr))
    for sim, r in rows.items():
        e = "l1o" if "l1o_meas_low_rms" in r else "full"
        f = lambda key: r[key]
        print(" | ".join([
            sim + ("*" if sim in HIGHLIGHT else ""),
            f"{f('full_meas_low_rms'):.3f}", f"{f(e + '_meas_low_rms'):.3f}",
            f"{f('full_meas_high_rms'):.3f}", f"{f(e + '_meas_high_rms'):.3f}",
            f"{f(e + '_meas_high_max'):.3f}", f"{f(e + '_meas_dr1high_rms'):.3f}",
            f"{f(e + '_meas_high_samesign'):.2f}{'+' if np.mean(r[e + '_meas_high_zmean']) > 0 else '-'}",
            f"{f(e + '_meas_low_samesign'):.2f}{'+' if np.mean(r[e + '_meas_low_zmean']) > 0 else '-'}",
            f"{f('fit_meas_high_rms'):.3f}",
            f"{f(e + '_fit_chi2diag_hires') / f(e + '_fit_npt_hires'):.2f}",
            f"{f(e + '_fit_chi2band_dr1'):.1f}/{r[e + '_fit_nband_dr1']} ({f(e + '_meas_chi2band_dr1'):.0f})",
            f"{f(e + '_fit_chi2band_hires'):.1f}/{r[e + '_fit_nband_hires']} ({f(e + '_meas_chi2band_hires'):.0f})",
        ]))


def print_table_fit(rows):
    """Emulator-only error: emu / Arinyo-fit projection - 1."""
    hdr = ("sim", "lo full", "lo L1O", "hi(k<6) full", "hi(k<6) L1O", "hiDR1 L1O", "max hi(k<6) L1O",
           "k>6 L1O", "sgn hi", "<hi>_z L1O", "sgn lo", "<lo>_z L1O")
    print(" | ".join(hdr))
    for sim, r in rows.items():
        e = "l1o" if "l1o_fit_low_rms" in r else "full"
        f = lambda key: r[key]
        print(" | ".join([
            sim + ("*" if sim in HIGHLIGHT else ""),
            f"{f('full_fit_low_rms'):.4f}", f"{f(e + '_fit_low_rms'):.4f}",
            f"{f('full_fit_high6_rms'):.4f}", f"{f(e + '_fit_high6_rms'):.4f}",
            f"{f(e + '_fit_dr1high_rms'):.4f}", f"{f(e + '_fit_high6_max'):.4f}",
            f"{f(e + '_fit_beyond6_rms'):.4f}",
            f"{f(e + '_fit_high6_samesign'):.2f}", f"{np.mean(r[e + '_fit_high6_zmean']):+.4f}",
            f"{f(e + '_fit_low_samesign'):.2f}", f"{np.mean(r[e + '_fit_low_zmean']):+.4f}",
        ]))


# ---------------------------------------------------------------------------
# Stage "mocks": residuals against the P1D cup1d actually fits (smoothed mocks),
# Arinyo-parameter pulls, training inputs.
# ---------------------------------------------------------------------------
ARINYO = ("bias", "bias_eta", "q1", "q2", "kvav", "av", "bv", "kp")
INPUT_KEYS = ("Delta2_p", "n_p", "alpha_p", "mF", "sigT_Mpc", "gamma", "kF_Mpc")
MOCK_BANDS = {  # name: (kkms_lo, kkms_hi) in s/km, inclusive upper edge
    "lo": (0.0, 0.02), "dr1edge": (0.02, 0.04), "hires": (0.04, 0.1),
}
FIG_Z = (2.25, 3.0, 3.75)


def mock_records(sim, lace_archive):
    """Snapshots exactly as cup1d builds an MPG mock (p1ds/factory.py + data_gadget.py).

    LaCE GadgetArchive(postproc="Cabayol23_fixp3d").get_testing_data(sim) (axis/phase average,
    default ind_rescaling), deep-copied, then BaseMockP1D.set_smoothing_Mpc with the
    ForestFlow P1DEmulator (CH24_mpgcen_gpr smoothing up to 0.7 kmax, blended to the raw
    P1D at 0.95 kmax, kmax = 4.25 /Mpc).
    """
    import copy
    from forestflow.emulator import P1DEmulator
    from cup1d.p1ds.synthetic.base_p1d_mock import BaseMockP1D

    global _SMOOTH_EMU
    if "_SMOOTH_EMU" not in globals():
        _SMOOTH_EMU = P1DEmulator("forest_mpg_gp")
    raw = copy.deepcopy(lace_archive.get_testing_data(sim))
    sm = BaseMockP1D.set_smoothing_Mpc(None, _SMOOTH_EMU, copy.deepcopy(raw), fprint=lambda *a, **k: None)
    return raw, sm


def main_mocks(results_fit=None):
    from lace.archive.gadget_archive import GadgetArchive

    lace_archive = GadgetArchive(postproc="Cabayol23_fixp3d")
    ff_archive = GadgetArchive3D(postproc="Cabayol23_fixp3d", addcentral=True)
    full = load_emulator("forest_mpg_gp")
    labels = list(full.input_labels)

    # training-set scatter of each fitted Arinyo parameter per z (all 31 training sims,
    # all tau rescalings, as the GP training set)
    train = [r for r in ff_archive.training_data if FIT_KEY in r]
    ztrain = np.array([r["z"] for r in train])
    zgrid = np.unique(np.round(ztrain, 4))
    par_train = np.array([[r[FIT_KEY][p] for p in ARINYO] for r in train])
    scatter = {float(z): par_train[np.isclose(ztrain, z)].std(axis=0) for z in zgrid}

    # 3. training inputs
    inp_rows = []
    for sim in SIMS:
        recs = (ff_archive.get_testing_data("mpg_seed") if sim == "mpg_seed" else
                [r for r in ff_archive.training_data if r["sim_label"] == sim])
        for r in recs:
            inp_rows.append((sim, r["z"], r.get("val_scaling", np.nan),
                             *[float(r.get(k, np.nan)) for k in INPUT_KEYS]))
    inp = np.array(inp_rows, dtype=object)
    np.savez(OUT / "training_inputs.npz", sim_label=inp[:, 0].astype(str),
             z=inp[:, 1].astype(float), val_scaling=inp[:, 2].astype(float),
             **{k: inp[:, 3 + j].astype(float) for j, k in enumerate(INPUT_KEYS)},
             note="ForestFlow GadgetArchive3D(Cabayol23_fixp3d) training_data (axis/phase "
                  "averaged, all tau rescalings) for mpg_0..29 + mpg_central; mpg_seed from "
                  "get_testing_data (ind_rescaling=0)")

    res_all, pulls = {}, {}
    check = []
    for isim, sim in enumerate(SIMS):
        raw, sm = mock_records(sim, lace_archive)
        raw = sorted([r for r in raw if ZMIN <= r["z"] <= ZMAX], key=lambda r: r["z"])
        sm = sorted([r for r in sm if ZMIN <= r["z"] <= ZMAX], key=lambda r: r["z"])
        # fits/inputs from the ForestFlow training archive, matched by z
        ffr = (ff_archive.get_testing_data("mpg_seed") if sim == "mpg_seed" else
               [r for r in ff_archive.training_data
                if r["sim_label"] == sim and np.isclose(r["val_scaling"], 1.0)])
        l1o = None if sim == "mpg_seed" else load_l1o_emulator("forest_mpg_gp", isim, sim)
        model = ArinyoModel(cosmology.Cosmology(cosmo_params_dict=raw[0]["cosmo_params"]))
        zs = np.array([r["z"] for r in raw])
        linear = model.linear.get_linear_theory(zs)
        # emulator inputs: the mock's own (LaCE Cabayol23_fixp3d archive) values, as cup1d's truth
        emu_in = [emulator_input(r, labels) for r in raw]
        pf = full.evaluate(emu_in)
        pl = l1o.evaluate(emu_in) if l1o else None
        out = {"z": zs, "k": [], "k_kms": [], "raw": [], "sm": [], "full": [], "l1o": [],
               "val_scaling": np.array([r.get("val_scaling", np.nan) for r in raw])}
        pull_z = []
        for iz, (r, s) in enumerate(zip(raw, sm)):
            f = min(ffr, key=lambda x: abs(x["z"] - r["z"]))
            assert abs(f["z"] - r["z"]) < 1e-3
            check.append(max(abs(f[n] / r[n] - 1) for n in labels))
            check.append(np.max(np.abs(f["P1D_Mpc"][1:] / r["P1D_Mpc"][1:] - 1)))
            kk = np.asarray(r["k_iMpc"])
            kkms = kk / r["dkms_diMpc"]
            sel = (kk > 0) & (kkms <= KMAX_KMS * (1 + 1e-9))
            k = kk[sel]
            out["k"].append(k)
            out["k_kms"].append(kkms[sel])
            out["raw"].append(np.asarray(r["P1D_Mpc"])[sel])
            out["sm"].append(np.asarray(s["P1D_Mpc"])[sel])
            P = lambda par: np.squeeze(model.P1D_Mpc(linear, r["z"], k, par))
            out["full"].append(P({n: float(pf[n][iz]) for n in full.output_labels}))
            pred = pl if pl is not None else pf
            if pl is not None:
                out["l1o"].append(P({n: float(pl[n][iz]) for n in l1o.output_labels}))
            # Arinyo pulls (L1O; full GP for the seed)
            sc = scatter[min(scatter, key=lambda z: abs(z - r["z"]))]
            pull_z.append([(float(pred[p][iz]) - f[FIT_KEY][p]) / sc[j] for j, p in enumerate(ARINYO)])
        pulls[sim] = np.array(pull_z)
        res_all[sim] = out
        print(sim, "done", flush=True)
    print(f"max rel. difference ForestFlow(Cabayol23_fixp3d) vs LaCE(Cabayol23) "
          f"inputs/P1D over all snapshots: {max(check):.2e}")
    return res_all, pulls, scatter


def summarise_mocks(res_all, pulls):
    rows = {}
    for sim, out in res_all.items():
        row = {}
        kinds = {"full": [e / s - 1 for e, s in zip(out["full"], out["sm"])],
                 "sm_raw": [s / r - 1 for s, r in zip(out["sm"], out["raw"])]}
        if out["l1o"]:
            kinds["l1o"] = [e / s - 1 for e, s in zip(out["l1o"], out["sm"])]
        masks = {b: [(kv > lo) & (kv <= hi * (1 + 1e-9)) for kv in out["k_kms"]]
                 for b, (lo, hi) in MOCK_BANDS.items()}
        masks["gt6"] = [k > KMAX_COV for k in out["k"]]
        for kind, rr in kinds.items():
            for b, msk in masks.items():
                parts = [r[m] for r, m in zip(rr, msk) if m.any()]
                if not parts:
                    continue
                v = np.concatenate(parts)
                means = np.array([r[m].mean() for r, m in zip(rr, msk) if m.any()])
                row[f"{kind}_{b}_rms"] = np.sqrt(np.mean(v ** 2))
                row[f"{kind}_{b}_mean"] = means.mean()
                row[f"{kind}_{b}_zmean"] = means
                row[f"{kind}_{b}_samesign"] = max((means > 0).sum(), (means < 0).sum()) / len(means)
                row[f"{kind}_{b}_nz"] = len(means)
        P = pulls[sim]
        iz, ip = np.unravel_index(np.argmax(np.abs(P)), P.shape)
        row["pull_max"] = P[iz, ip]
        row["pull_par"] = ARINYO[ip]
        row["pull_z"] = out["z"][iz]
        row["pull_rms"] = np.sqrt(np.mean(P ** 2))
        row["pull_rms_par"] = np.sqrt(np.mean(P ** 2, axis=0))
        rows[sim] = row
    return rows


def print_table_mocks(rows):
    print("Residual vs the smoothed mock P1D (L1O GP; full GP for mpg_seed). rms [%] / z-mean [%] / same-sign fraction")
    hdr = ["sim", "lo <0.02", "DR1edge 0.02-0.04", "hires 0.04-0.1", "k>6/Mpc",
           "full GP hires rms", "sm/raw hires rms,mean", "sm/raw k>6 mean", "Arinyo max|pull| (par, z)", "rms pull"]
    print(" | ".join(hdr))
    for sim, r in rows.items():
        e = "l1o" if "l1o_lo_rms" in r else "full"
        cell = lambda b: (f"{100 * r[f'{e}_{b}_rms']:.1f} / {100 * r[f'{e}_{b}_mean']:+.1f} / "
                          f"{r[f'{e}_{b}_samesign']:.2f}" + (f" (n={r[f'{e}_{b}_nz']})" if b == "gt6" else ""))
        print(" | ".join([
            sim + ("*" if sim in HIGHLIGHT else ""), cell("lo"), cell("dr1edge"), cell("hires"), cell("gt6"),
            f"{100 * r['full_hires_rms']:.1f}",
            f"{100 * r['sm_raw_hires_rms']:.2f}, {100 * r['sm_raw_hires_mean']:+.2f}",
            f"{100 * r['sm_raw_gt6_mean']:+.2f}" if "sm_raw_gt6_mean" in r else "-",
            f"{r['pull_max']:+.2f} ({r['pull_par']}, {r['pull_z']:.2f})", f"{r['pull_rms']:.2f}",
        ]))


def plot_mocks(res_all, fname):
    sims = HIGHLIGHT + ["mpg_central", "mpg_seed"]
    fig, axes = plt.subplots(1, len(FIG_Z), figsize=(17, 5.2), sharey=True)
    for ax, zt in zip(axes, FIG_Z):
        for i, sim in enumerate(sims):
            out = res_all[sim]
            emu = "l1o" if out["l1o"] else "full"
            iz = np.argmin(np.abs(out["z"] - zt))
            r = out[emu][iz] / out["sm"][iz] - 1
            ls = "--" if sim in ("mpg_central", "mpg_seed") else "-"
            ax.plot(out["k_kms"][iz], r, color=f"C{i}", ls=ls, lw=1.5,
                    label=sim + (" (full GP)" if emu == "full" else ""))
        out = res_all["mpg_0"]
        iz = np.argmin(np.abs(out["z"] - zt))
        M = out["k"][iz][0] / out["k_kms"][iz][0]
        ax.axvline(KBAND, color="k", ls=":", lw=0.8)
        ax.axvline(KMAX_KMS_DR1, color="k", ls="--", lw=0.8, label="DR1 kmax 0.04")
        ax.axvline(KMAX_KMS, color="k", ls="-", lw=0.8, label="hires kmax 0.1")
        ax.axvline(KMAX_COV / M, color="r", ls="-.", lw=0.9, label=f"6/Mpc = {KMAX_COV / M:.3f} s/km (mpg_0)")
        ax.axvspan(0.7 * 4.25 / M, 0.95 * 4.25 / M, color="y", alpha=0.15, label="smoothing -> raw blend")
        ax.axhspan(-0.01, 0.01, color="0.88", zorder=0)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_title(f"z = {out['z'][iz]:.2f}")
        ax.set_xlabel(r"$k_\parallel$ [s/km]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("L1O GP / smoothed mock P1D - 1")
    axes[0].set_ylim(-0.12, 0.12)
    axes[-1].legend(fontsize=7, ncol=2)
    fig.suptitle("forest_mpg_gp leave-one-out P1D vs the cup1d MPG mock (CH24 smoothing), at the snapshots")
    fig.tight_layout()
    fig.savefig(fname, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Stage "exact": emulator-exact mock P1D files for cup1d's ``mock_p1d_file``
# ---------------------------------------------------------------------------
EXACT_BOXES = ["mpg_0", "mpg_7", "mpg_13", "mpg_14", "mpg_18", "mpg_24", "mpg_central"]
EXACT_KMAX_MPC = 10.0  # cup1d's Gadget mock uses k < 10 /Mpc; 0.1 s/km is <= 9.4 /Mpc at z <= 4.5
EXACT_OUT = OUT.parent / "emu_exact"


def main_exact(check_box="mpg_7", check_z=(2.25, 3.0, 4.0)):
    """Full-GP P1D at every snapshot of the cup1d MPG mock records, at the box's own inputs.

    Records = LaCE GadgetArchive(postproc="Cabayol23_fixp3d").get_testing_data(box), as
    cup1d/p1ds/factory.py builds the mock (all snapshots, z = 2.0 ... 4.5). The file holds the
    P1D on that archive k grid, 0 < k < 10 /Mpc; override_snapshots keeps the ratio to the
    simulation constant beyond it (never used: data_gadget keeps k < 10 /Mpc).
    """
    import copy
    from lace.archive.gadget_archive import GadgetArchive
    from forestflow.emulator import P1DEmulator
    from cup1d.p1ds.factory import override_snapshots
    from cup1d.p1ds.synthetic.base_p1d_mock import BaseMockP1D, simulation_p1d_at_z

    EXACT_OUT.mkdir(parents=True, exist_ok=True)
    lace_archive = GadgetArchive(postproc="Cabayol23_fixp3d")
    full = load_emulator("forest_mpg_gp")
    labels = list(full.input_labels)
    zmax_emu = full.metadata.get("model_domain", {}).get("zmax", np.inf)
    gp_p1d = {}
    for box in EXACT_BOXES:
        recs = sorted(lace_archive.get_testing_data(box), key=lambda r: r["z"])
        kall = np.asarray(recs[0]["k_iMpc"])
        for r in recs:
            assert np.allclose(r["k_iMpc"], kall)
        k = kall[(kall > 0) & (kall < EXACT_KMAX_MPC)]
        zs = np.array([r["z"] for r in recs])
        assert zs.max() <= zmax_emu, (box, zs.max(), zmax_emu)
        model = ArinyoModel(cosmology.Cosmology(cosmo_params_dict=recs[0]["cosmo_params"]))
        linear = model.linear.get_linear_theory(zs)
        pred = full.evaluate([emulator_input(r, labels) for r in recs])
        P = np.array([np.squeeze(model.P1D_Mpc(linear, z, k, {n: float(pred[n][iz]) for n in full.output_labels}))
                      for iz, z in enumerate(zs)])
        assert np.all(np.isfinite(P)) and np.all(P > 0), box
        kkms_max = np.array([k[-1] / r["dkms_diMpc"] for r in recs])
        fname = EXACT_OUT / f"{box}_fullgp_p1d.npz"
        np.savez(fname, z=zs, k_iMpc=k, P1D_Mpc=P, emulator="forest_mpg_gp", sim_label=box,
                 inputs=np.array([[r[n] for n in labels] for r in recs]), input_labels=np.array(labels),
                 note="full-GP (forest_mpg_gp) Arinyo P1D (P1DIntegratorKMu) at the box's own emulator "
                      "inputs from LaCE GadgetArchive(Cabayol23).get_testing_data; for cup1d mock_p1d_file")
        gp_p1d[box] = (zs, k, P)
        print(f"{box}: {len(zs)} snapshots z = {zs.min():.2f}..{zs.max():.2f}, k = {k[0]:.3f}..{k[-1]:.3f} /Mpc "
              f"(k_kms max {kkms_max.min():.3f}..{kkms_max.max():.3f} s/km), P1D range "
              f"{P.min():.3g}..{P.max():.3g} -> {fname}")

    # check: cup1d's own path (override_snapshots -> set_smoothing_Mpc -> simulation_p1d_at_z)
    smooth_emu = P1DEmulator("forest_mpg_gp")
    recs = copy.deepcopy(lace_archive.get_testing_data(check_box))
    recs = override_snapshots(recs, str(EXACT_OUT / f"{check_box}_fullgp_p1d.npz"))
    recs = BaseMockP1D.set_smoothing_Mpc(None, smooth_emu, recs, fprint=lambda *a, **k: None)
    zs, k, P = gp_p1d[check_box]
    print(f"check {check_box}: cup1d mock P1D (override + smoothing + spline) / full-GP P1D - 1")
    for zc in check_z:
        iz = np.argmin(np.abs(zs - zc))
        spline, kgrid = simulation_p1d_at_z(recs, zs[iz])
        dk = recs[iz]["dkms_diMpc"]
        for lab, msel in (("k_kms<=0.04", k / dk <= 0.04), ("0.04<k_kms<=0.1", (k / dk > 0.04) & (k / dk <= 0.1)),
                          ("all k<10/Mpc", k > 0)):
            ratio = spline(k[msel]) / P[iz][msel] - 1
            print(f"  z={zs[iz]:.2f} {lab:16s} max|r| = {np.max(np.abs(ratio)):.2e}  rms = {np.sqrt(np.mean(ratio**2)):.2e}")
        # raw override alone (before smoothing)
        raw = np.asarray(recs[iz]["P1D_Mpc"])
    return gp_p1d


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["fit", "mocks", "exact", "all"], default="all",
                    help="fit: emu vs measured/Arinyo fit (first study); mocks: emu vs smoothed mock, "
                         "Arinyo pulls, training inputs")
    stage = ap.parse_args().stage
    if stage == "exact":
        main_exact()
        raise SystemExit
    if stage in ("mocks", "all"):
        res_all, pulls, scatter = main_mocks()
        mrows = summarise_mocks(res_all, pulls)
        print_table_mocks(mrows)
        print("rms pull per Arinyo parameter, averaged over sims:",
              dict(zip(ARINYO, np.round(np.sqrt(np.mean([r["pull_rms_par"] ** 2 for r in mrows.values()], axis=0)), 2))))
        np.savez(OUT / "emulator_vs_mocks.npz", results=np.array(res_all, dtype=object),
                 rows=np.array(mrows, dtype=object), pulls=np.array(pulls, dtype=object),
                 scatter=np.array(scatter, dtype=object), arinyo_names=np.array(ARINYO))
        plot_mocks(res_all, OUT / "l1o_vs_smoothed_mock.png")
        if stage == "mocks":
            raise SystemExit
    results, cov = main()
    rows = summarise(results, cov)
    # sanity: L1O emu/fit residuals for k < 6 must reproduce the stored l1O file (same evaluation)
    zz_cov, k_cov = np.asarray(cov["zz"]), np.asarray(cov["k_iMpc"])
    dmax = 0.0
    for i in range(30):
        res = results[f"mpg_{i}"]
        for iz, z in enumerate(res["z"]):
            jz = np.argmin(np.abs(zz_cov - z))
            m = res["k"][iz] < KMAX_COV
            mine = res["l1o"][iz][m] / res["fit"][iz][m] - 1
            dmax = max(dmax, np.max(np.abs(mine - cov["rel_diff"][i, jz, : m.sum()])))
    print(f"max |L1O emu/fit residual - stored rel_diff| (k<6) = {dmax:.2e}")
    print_table(rows)
    print()
    print_table_fit(rows)
    np.savez(OUT / "emulator_small_scales.npz",
             results=np.array(results, dtype=object), rows=np.array(rows, dtype=object))
    plot_residuals(results, OUT / "l1o_residuals_vs_k.png")
    plot_bars(rows, OUT / "l1o_rms_per_sim.png")
    print("saved to", OUT)
