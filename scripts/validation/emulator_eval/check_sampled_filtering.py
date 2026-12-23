"""Check the sampled filtering scale (forest_mpg7a: igm_params + kF_filt_kms) in cup1d.

    python scripts/validation/emulator_eval/check_sampled_filtering.py [config]

Default config: the generated mpg_central mock of the evaluation pipeline
($SCRATCH/emulator_eval/forest_mpg7a/configs/mpg_central.yaml; run minimizers.py once, or pass any config).
- the free parameters include kF_filt_kms_*, the hull has kF_filt_Mpc, the kF_filt_kms prior;
- the theory kF_filt_Mpc at the fiducial against the mpg_central history (own z_rei) of ForestFlow;
- NumPy theory path against the prepared NumPy and JAX forward models (kF_filt_Mpc and Arinyo coefficients) at the
  fiducial and at shifted kF_filt nodes.
"""
import sys

import numpy as np

from cup1d.configuration import Args
from cup1d.inference import Analysis

cfg = sys.argv[1] if len(sys.argv) > 1 else "/pscratch/sd/j/jjchaves/emulator_eval/forest_mpg7a/configs/mpg_central.yaml"
args = Args.from_yaml(cfg, verbose=False, path_out="/pscratch/sd/j/jjchaves/emulator_eval/check")
an = Analysis(args, out_folder=args.out_folder)
like, theory = an.fitter.like, an.fitter.like.theory
names = list(like.free_params)
print("kF_filt parameters:", [n for n in names if n.startswith("kF_filt")])
print("hull inputs:", list(theory.training_domain.params))
print("kF_filt_kms prior:", theory.model_igm.priors.get("kF_filt_kms"))
theta0 = np.array([like.free_params[n]["value"] for n in names], float)
z = np.asarray(like._union_emulator_grid()[0], float)

import forestflow, os
hist = np.load(os.path.join(os.path.dirname(forestflow.__path__[0]), "data", "mpg_filtering_histories.npy"),
               allow_pickle=True).item()["mpg_central"]
o = np.argsort(hist["z"])
ref = np.interp(z, hist["z"][o], hist["kF_filt_Mpc"][o])

from cup1d.numerics.backend import Backend
from cup1d.numerics.projection import build_forward_model, prepare_forward_model
import jax
import jax.numpy as jnp
jax.config.update("jax_enable_x64", True)
filt = [i for i, n in enumerate(names) if n.startswith("kF_filt")]
for label, shift in (("fiducial", 0.0), ("kF_filt nodes x1.1", 0.1)):
    th = theta0.copy()
    th[filt] *= 1 + shift
    columns = {n: np.array([v]) for n, v in zip(names, th)}
    call = theory.get_emulator_calls(z, like_params=columns, return_dkms_diMpc=False)
    k_theory = np.asarray(call["kF_filt_Mpc"])[0]
    if shift == 0:
        print("kF_filt_Mpc theory / mpg_central history - 1 (the fiducial is a quadratic fit):",
              np.round(k_theory / ref - 1, 4))
    ari_theory = np.column_stack([theory.emulator.model.evaluate_arinyo(call)[l][0]
                                  for l in theory.emulator.model.emulator.output_labels])
    for name, xp in (("numpy", np), ("jax", jnp)):
        be = Backend(name, xp)
        out = build_forward_model(prepare_forward_model(like, be, reference=False), be)(xp.asarray(th))
        k_prep = np.asarray(out["emulator_inputs"]["kF_filt_Mpc"])[0]
        print(f"{label:20s} prepared {name}: max |rel diff| kF_filt {np.max(abs(k_prep / k_theory - 1)):.1e}, "
              f"Arinyo {np.max(abs(np.asarray(out['arinyo'])[0] / ari_theory - 1)):.1e}")
