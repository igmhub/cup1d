"""Cosmic-variance covariance of a smoothed simulation mock.

A mock built from one simulation (not fixed-and-paired, as Nyx and ACCEL2)
carries the cosmic variance of its box. The smoothing of the mock is not
linear, so the covariance is propagated by Monte Carlo through the exact mock
pipeline:

1. Noise-to-signal of the raw simulation P1D, per line-of-sight Fourier mode
   of the box (side L, transverse area A = L^2), from the Gaussian variance of
   a P1D estimated from all skewers of the box::

       sigma^2[P1D(k_par)] = (1/A) int d^2k_perp/(2 pi)^2 P3D(k_par, k_perp)^2

   with P3D the ForestFlow Arinyo model at the simulation cosmology, the mean
   flux of the simulation, and the thermal state and pressure of the
   fixed-cosmology best fit (``igm_truth.py``). One
   noise-to-signal curve (the mean over the snapshots, in comoving k) is used
   for every redshift. The archive P1D is the average over the 3 box axes,
   whose fluctuations are independent (tested on nyx_central / nyx_seed: the
   scatter between axes matches sigma per mode, 0.98 on average over modes
   1-12, and the axes are uncorrelated), so sigma is divided by sqrt(n_axes).
2. Realizations: one relative fluctuation per box mode, ``delta(k) ~
   N(0, sigma_rel(k))``, the same for every snapshot (the snapshots evolve the
   same initial conditions), applied to the raw P1D of every snapshot.
3. Every realization goes through the mock pipeline: snapshot replacement /
   averaging of the configuration, smoothing (LaCE CH24_mpgcen_gpr with the
   high-k blend), interpolation to the data k (and z, ACCEL2) grids.
4. The relative covariance of the mock P1D over the realizations, times the
   mock P1D at both points, is the cosmic-variance covariance, with the
   cross-covariance between data sets of the same simulation (DR1 + hires).

Usage (from the cup1d repository)::

    python scripts/validation/cosmic_variance/cv_covariance.py \\
        configs/mocks/nyx_central/DESIY1_QMLE3_forest_mpg_gp.yaml \\
        --igm_truth $SCRATCH/cv_igm_truth/nyx_central/igm_truth.json --igm_nodes 4 \\
        --n_real 1000 --out $SCRATCH/cv_covariance/nyx_central_DESIY1_QMLE3.npz

See cv_covariance_checks.py (notebook) for the checks (noise-to-signal, against the
nyx_seed - nyx_central difference).
"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator, interp1d


def simulation_records(args):
    """Raw snapshots of the mock as the factory reads them (replacement, average)."""
    from cup1d.p1ds.factory import (_mock_archive, average_snapshots, replace_snapshots,
                                    split_mock_label)

    sim_label, _ = split_mock_label(args.data_label[0])
    archive = _mock_archive("mpg" if sim_label.startswith("mpg") else "nyx")
    records = copy.deepcopy(archive.get_testing_data(sim_label))
    if getattr(args, "mock_replace_z", None):
        records = replace_snapshots(records, args.mock_replace_z, fprint=lambda *a: None)
    average = getattr(args, "mock_average_sims", None)
    if average:
        others = []
        for label, rep in average.items():
            other = copy.deepcopy(archive.get_testing_data(label))
            others.append(replace_snapshots(other, rep, fprint=lambda *a: None) if rep else other)
        records = average_snapshots([records] + others, fprint=lambda *a: None)
    return sim_label, records


def igm_truth_per_snapshot(records, igm_truth_file, n_nodes):
    """IGM truth (ForestFlow inputs) at each snapshot.

    Thermal state (sigT, gamma) and pressure (kF) from the fixed-cosmology fit
    (their meaning differs between simulation codes); mean flux from the
    simulation itself.
    """
    runs = json.loads(Path(igm_truth_file).read_text())
    fit = [f for f in runs["fits"] if f["n_nodes"] == n_nodes]
    if not fit:
        raise ValueError(f"no fit with {n_nodes} nodes in {igm_truth_file}")
    best, zfit = fit[0]["best_fit"], np.asarray(fit[0]["z"])
    out = []
    for r in records:
        M = r["dkms_diMpc"]
        out.append({
            "mF": float(r["mF"]),
            "gamma": float(np.interp(r["z"], zfit, best["gamma"])),
            "sigT_Mpc": float(np.interp(r["z"], zfit, best["sigT_kms"])) / M,
            "kF_Mpc": float(np.interp(r["z"], zfit, best["kF_kms"])) * M,
        })
    return out


def noise_to_signal(records, igm, cosmology, kmax_Mpc=10.0, n_kperp=600):
    """Relative Gaussian error of the raw P1D per box mode, shape (n_snap, n_k).

    Returns the box side, the mode wavenumbers, sigma/P1D per snapshot and
    the P1D of the truth (the k_perp integral of P3D: ForestFlow's P1D at the
    truth), to compare with the simulation P1D.
    """
    from forestflow.emulator import load_emulator
    from forestflow.model import ArinyoModel

    k = np.asarray(records[0]["k_iMpc"], dtype=float)
    dk = np.min(np.diff(k[k > 0]))
    L = 2 * np.pi / dk
    keep = (k > 0) & (k <= kmax_Mpc)
    kpar = k[keep]
    kperp = np.geomspace(1e-4, 200.0, n_kperp)
    emu = load_emulator()
    model = ArinyoModel(cosmology)
    rel = np.zeros((len(records), len(k)))
    p1d_truth = np.full((len(records), len(k)), np.nan)
    for i, (r, pars) in enumerate(zip(records, igm)):
        inputs = {"Delta2_p": r["Delta2_p"], "n_p": r["n_p"], **pars}
        ari = emu.evaluate(inputs)
        lin = model.linear.get_linear_theory(r["z"])
        KP, KT = np.meshgrid(kpar, kperp, indexing="ij")
        kk = np.sqrt(KP**2 + KT**2)
        p3d = np.asarray(model.P3D_Mpc_k_mu(lin, r["z"], kk.ravel(), (KP / kk).ravel(), ari)).reshape(kk.shape)
        p1d = np.trapezoid(p3d * KT, kperp, axis=1) / (2 * np.pi)
        var = np.trapezoid(p3d**2 * KT, kperp, axis=1) / (2 * np.pi) / L**2
        rel[i, keep] = np.sqrt(var) / p1d
        p1d_truth[i, keep] = p1d
    return L, k, rel, p1d_truth


def mock_on_data(records, smoothing_emulator, data_sets):
    """Smoothed mock P1D on the grids of every data set (concatenated, km/s)."""
    from cup1d.p1ds.synthetic.base_p1d_mock import BaseMockP1D

    recs = BaseMockP1D.set_smoothing_Mpc(None, smoothing_emulator, copy.deepcopy(records),
                                         fprint=lambda *a: None)
    zsim = np.array([r["z"] for r in recs])
    out = []
    for data in data_sets:
        zs = np.atleast_1d(np.asarray(data.z, dtype=float))
        native = all(np.isclose(zsim, z, atol=1e-3).any() for z in zs)
        if not native:
            k_sim = recs[0]["k_iMpc"]
            sel = (k_sim > 0) & (k_sim < 10)
            grid = RegularGridInterpolator((zsim, k_sim[sel]),
                                           np.log([r["P1D_Mpc"][sel] for r in recs]))
        for iz, z in enumerate(zs):
            M = data.dkms_diMpc_z[iz]
            kd = np.asarray(data.k_ikms[iz]) * M
            if native:
                r = recs[int(np.argmin(np.abs(zsim - z)))]
                ks, ps = r["k_iMpc"], r["P1D_Mpc"]
                if ks[0] == 0:
                    ks, ps = ks[1:], ps[1:]
                out.append(interp1d(ks, ps, "cubic")(kd) * M)
            else:
                out.append(np.exp(grid(np.column_stack([np.full_like(kd, z), kd]))) * M)
    return np.concatenate(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("config")
    parser.add_argument("--igm_truth", required=True, help="igm_truth.json of igm_truth.py")
    parser.add_argument("--igm_nodes", type=int, required=True, help="node count chosen in igm_truth_nodes.py (notebook)")
    parser.add_argument("--n_real", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n_axes", type=int, default=3,
                        help="independent box axes averaged in the archive P1D (sigma / sqrt(n_axes))")
    parser.add_argument("--out", required=True)
    parser.add_argument("--p1d_file", default=None,
                        help="npz (z, k_iMpc, P1D_Mpc) of another box of the same simulation (e.g. an ACCEL2 frontier "
                             "box): each snapshot takes that box's own k grid and P1D, so the box side L follows from "
                             "its mode spacing (the IGM and cosmology of the records are kept)")
    arguments = parser.parse_args()

    from cup1d.configuration import Args
    from cup1d.inference import Analysis
    from cup1d.theory.cosmology import set_cosmo
    from lace.emulator import emulator_manager

    # outputs of Analysis (empty chain folders) go next to --out, not into the repo
    args = Args.from_yaml(arguments.config, verbose=False,
                          path_out=str(Path(arguments.out).parent / "analysis"), out_folder=None)
    analysis = Analysis(args)
    data_sets = [analysis.like.data[label] for label in args.data_label]
    for data in data_sets:
        data.dkms_diMpc_z = analysis.like.theory.fid_cosmo["cosmo"].get_dkms_dMpc(
            np.atleast_1d(np.asarray(data.z, dtype=float)))
    # the mock was built with the true cosmology's dkms_diMpc of each snapshot;
    # the k (km/s) -> k (Mpc) mapping of the data grid uses the same values
    sim_label, records = simulation_records(args)
    if arguments.p1d_file:
        f = np.load(arguments.p1d_file)
        fz, fk, fp = np.asarray(f["z"], float), np.asarray(f["k_iMpc"], float), np.asarray(f["P1D_Mpc"], float)
        for r in records:
            j = np.flatnonzero(np.abs(fz - r["z"]) < 1e-3)
            if j.size == 0:
                raise ValueError(f"--p1d_file {arguments.p1d_file}: no P1D at z = {r['z']}")
            r["k_iMpc"], r["P1D_Mpc"] = np.concatenate([[0.0], fk]), np.concatenate([[fp[j[0]][0]], fp[j[0]]])
        sim_label = f"{sim_label} with the P1D of {Path(arguments.p1d_file).stem}"
    zsim = np.array([r["z"] for r in records])
    for data in data_sets:
        zs = np.atleast_1d(np.asarray(data.z, dtype=float))
        data.dkms_diMpc_z = np.interp(zs, zsim, [r["dkms_diMpc"] for r in records])

    igm = igm_truth_per_snapshot(records, arguments.igm_truth, arguments.igm_nodes)
    cosmology = set_cosmo(cosmo_label=args.true_cosmo_label)
    L, k, rel, p1d_truth = noise_to_signal(records, igm, cosmology)
    # the truth must describe the simulation: ForestFlow P1D at the truth
    # against the simulation P1D (raw, per snapshot, 0 < k < 3/Mpc)
    p1d_sim = np.array([np.asarray(r["P1D_Mpc"], dtype=float) for r in records])
    test = (k > 0) & (k < 3)
    ratio = p1d_truth[:, test] / p1d_sim[:, test] - 1
    for i, z in enumerate(zsim):
        print(f"  z = {z:.2f}: truth / simulation P1D - 1 for k < 3/Mpc: mean {np.mean(ratio[i]):+.3f}, "
              f"rms {np.sqrt(np.mean(ratio[i] ** 2)):.3f}, max |.| {np.max(np.abs(ratio[i])):.3f}", flush=True)
    # one noise-to-signal curve for every redshift (snapshots in the data range)
    in_range = (zsim >= min(d.z.min() for d in data_sets) - 0.25) & (zsim <= max(d.z.max() for d in data_sets) + 0.25)
    rel_common = rel[in_range].mean(axis=0) / np.sqrt(arguments.n_axes)
    print(f"{sim_label}: L = {L:.1f} Mpc; sigma_rel of the first modes "
          f"{np.round(rel_common[k > 0][:5], 4)}; spread over z "
          f"{np.round(rel[in_range][:, k > 0][:, :5].std(axis=0) / rel_common[k > 0][:5], 3)}", flush=True)

    smoothing = emulator_manager.set_emulator(emulator_label="CH24_mpgcen_gpr")
    nominal = mock_on_data(records, smoothing, data_sets)
    rng = np.random.default_rng(arguments.seed)
    deltas = np.zeros((arguments.n_real, len(nominal)))
    for j in range(arguments.n_real):
        noise = 1 + rel_common * rng.standard_normal(len(k))
        noisy = copy.deepcopy(records)
        for r in noisy:
            r["P1D_Mpc"] = np.asarray(r["P1D_Mpc"]) * noise
        deltas[j] = mock_on_data(noisy, smoothing, data_sets) / nominal - 1
        if (j + 1) % 100 == 0:
            print(f"  {j + 1} realizations", flush=True)
    cov_rel = np.cov(deltas, rowvar=False)
    mock = np.concatenate([d.full_P1D_kms for d in data_sets])
    sizes = [len(d.full_P1D_kms) for d in data_sets]
    if sum(sizes) != len(nominal):
        raise ValueError("data-grid sizes differ from the mock P1D: check the k cuts")
    out = Path(arguments.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, cov_rel=cov_rel, cov=cov_rel * np.outer(mock, mock), mock=mock, nominal=nominal,
             data_labels=np.array(args.data_label), sizes=np.array(sizes),
             full_zs=np.concatenate([d.full_zs for d in data_sets]),
             full_k_ikms=np.concatenate([d.full_k_ikms for d in data_sets]),
             data_sigma=np.concatenate([np.sqrt(np.diag(d.full_cov_P1D_kms)) for d in data_sets]),
             data_sigma_stat=np.concatenate([np.sqrt(np.diag(d.full_cov_stat_P1D_kms)) for d in data_sets]),
             n_axes=arguments.n_axes,
             k_box=k, rel_box=rel, p1d_truth_box=p1d_truth, p1d_sim_box=p1d_sim, rel_common=rel_common, z_box=zsim, L_Mpc=L,
             n_real=arguments.n_real, igm_nodes=arguments.igm_nodes, config=arguments.config)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
