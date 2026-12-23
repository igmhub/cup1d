"""forest_mpg7 in cup1d: kF_filt_Mpc of the NumPy theory path against the prepared NumPy/JAX path, node convergence of
the filtering integral (4, 8, 16, 64 nodes) at the fiducial IGM and at shifted sigT histories, and the GP Arinyo
coefficients of both paths. python check_cup1d_mpg7.py [config]"""
import sys
import numpy as np
from cup1d.configuration import Args
from cup1d.inference import Analysis
from cup1d.utils.utils import get_path_repo
from cup1d.theory.emulator_inputs import filtering_input, filtering_factor

cfg = sys.argv[1] if len(sys.argv) > 1 else "configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg7_dr1cont.yaml"
args = Args.from_yaml(f"{get_path_repo('cup1d')}/{cfg}", verbose=False, path_out="/pscratch/sd/j/jjchaves/ff_small_scales/mpg7/check")
an = Analysis(args, out_folder=args.out_folder)
like, theory = an.fitter.like, an.fitter.like.theory
names = list(like.free_params)
theta0 = np.array([like.free_params[n]["value"] for n in names], float)
z = np.asarray(like._union_emulator_grid()[0], float)
print("emulator inputs:", theory.emulator.emu_params, "z:", z)
columns = {n: np.array([v]) for n, v in zip(names, theta0)}
call = theory.get_emulator_calls(z, like_params=columns, return_dkms_diMpc=False)
k_theory = np.asarray(call["kF_filt_Mpc"])[0]
print("kF_filt_Mpc (theory path):", np.round(k_theory, 4))
from cup1d.numerics.backend import Backend
from cup1d.numerics.projection import build_forward_model, prepare_forward_model
import jax, jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
for name, xp in (("numpy", np), ("jax", jnp)):
    be = Backend(name, xp)
    out = build_forward_model(prepare_forward_model(like, be, reference=False), be)(xp.asarray(theta0))
    k_prep = np.asarray(out["emulator_inputs"]["kF_filt_Mpc"])[0]
    print(f"prepared {name}: max |rel diff| kF_filt vs theory {np.max(abs(k_prep / k_theory - 1)):.2e};",
          f"Arinyo max |rel diff| vs theory GP {np.max(abs(np.asarray(out['arinyo'])[0] / np.column_stack([theory.emulator.model.evaluate_arinyo(call)[l][0] for l in theory.emulator.model.emulator.output_labels]) - 1)):.2e}")
T = theory.model_igm.models["T_model"]
sig_names = [n for n in names if n.startswith("sigT_kms")]
fac = filtering_factor(theory.fid_cosmo["cosmo"])
for label, shift in (("fiducial", 0.0), ("sigT coefficients +0.2", 0.2), ("-0.2", -0.2)):
    col = {n: np.array([v + (shift if n in sig_names else 0.0)]) for n, v in zip(names, theta0)}
    ref = filtering_input(z, T, col, fac, n_nodes=64)[0]
    print(f"{label:24s} nodes 4/8/16 max |rel err| vs 64: " + " ".join(f"{np.max(abs(filtering_input(z, T, col, fac, n_nodes=n)[0] / ref - 1)):.1e}" for n in (4, 8, 16)))
