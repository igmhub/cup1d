"""Mock bins below the simulation's lowest k: power-law tail against other extrapolations.

    python scripts/validation/setup_time/lowk_tail_check.py

At every data bin of the mpg_central DR1+hires mock below the box fundamental (k < 0.093/Mpc), the
Lyman-alpha-only P1D of the mock (power law from the two lowest simulated k) is compared with
(a) a quadratic in (ln k, ln P) through the 4 lowest smoothed simulation points, extrapolated, and
(b) the mpg_central forecast at the truth (emulator), in % and in units of the data error.
"""
import numpy as np

from cup1d import Analysis, Args

out = "/pscratch/sd/j/jjchaves/setup_profile/emu_scale"


def load(config):
    args = Args.from_yaml(config, verbose=False)
    args.numerical_backend = "numpy"
    an = Analysis(args, out_folder=out, create_output=False)
    return an.fitter.like.data, an.fitter.like.theory


mock, theory = load("configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_dr1cont.yaml")
fcst, _ = load("configs/forecasts/DESIY1_QMLE3__Karacayli2022_mpgcen_forest_mpg_gp_sq_dr1cont.yaml")
for key, d in mock.items():
    f = fcst["forecast_" + key.split("@")[1]]
    print(f"{key}: {len(d.full_zs)} bins (forecast {len(f.full_zs)})")
for key, d in mock.items():
    f = fcst["forecast_" + key.split("@")[1]]
    for iz, z in enumerate(d.z):
        dk = float(np.atleast_1d(theory.fid_cosmo["cosmo"].get_dkms_dMpc(np.array([z])))[0])
        k_Mpc = d.k_ikms[iz] * dk
        low = np.flatnonzero(k_Mpc < 0.0931)
        if len(low) == 0:
            continue
        jf0 = int(np.argmin(np.abs(f.z - z)))
        nxt = np.arange(low[-1] + 1, low[-1] + 4)
        r = d.P1Dsmooth_kms[iz][nxt] / np.interp(d.k_ikms[iz][nxt], f.k_ikms[jf0], f.P1Dsmooth_kms[jf0]) - 1
        print(f"  {key} z={z:.1f} next 3 bins (simulated): mock Lya vs forecast Lya "
              + " ".join(f"{100*x:+.2f}%" for x in r))
        jf = int(np.argmin(np.abs(f.z - z)))
        lya_m = d.P1Dsmooth_kms[iz][low]
        lya_f = np.interp(d.k_ikms[iz][low], f.k_ikms[jf], f.P1Dsmooth_kms[jf])
        sig = np.sqrt(np.diag(d.cov_P1D_kms[iz]))[low]
        # quadratic in (ln k, ln P) through the 4 lowest smoothed simulation points (bin centres)
        from cup1d.p1ds.synthetic.base_p1d_mock import simulation_p1d_at_z
        records = d.testing_data  # smoothed simulation snapshots of the mock
        sim_p1d, sim_k = simulation_p1d_at_z(records, z)
        kk = np.sort(sim_k)[:4]
        c = np.polyfit(np.log(kk), np.log(sim_p1d(kk)), 2)
        quad = np.exp(np.polyval(c, np.log(k_Mpc[low]))) * dk
        # the mock's own value at the bin centre (power-law tail), to compare like with like
        from cup1d.p1ds.synthetic.base_p1d_mock import p1d_kms_function
        tail = p1d_kms_function(sim_p1d, sim_k, dk)(d.k_ikms[iz][low])
        for j, i in enumerate(low):
            print(f"  {key} z={z:.1f} k={k_Mpc[i]:.4f}/Mpc: tail vs quadratic {100*(tail[j]/quad[j]-1):+.2f}% "
                  f"({(tail[j]-quad[j])/sig[j]:+.3f} sigma); mock Lya vs forecast Lya "
                  f"{100*(lya_m[j]/lya_f[j]-1):+.2f}% ({(lya_m[j]-lya_f[j])/sig[j]:+.3f} sigma)")
