"""Full evaluation of one emulator against the references: accuracy, extrapolation, derivatives, rays, minimizers,
blob profile, report.

    python scripts/validation/emulator_eval/run_eval.py <label>
        [--steps accuracy extrapolation derivatives rays minimizers blob report]
        [--title "..."] [--idea "..."]

Login node only (CPU JAX, at most 3 minimizers at a time). Every step writes to $SCRATCH/emulator_eval/<label>/ and
can be re-run alone; ``report`` only reads. Rays use the DR1+hires posteriors in POSTERIORS (each chain's own
emulator plus the references and the label). See README.md in this folder.
"""
import argparse
import os
import subprocess
from pathlib import Path

CUP1D = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PY = str(Path.home() / "miniconda3/envs/lace/bin/python")
OUT = Path("/pscratch/sd/j/jjchaves/emulator_eval")
REFS = ["forest_mpg_gp", "forest_mpg7"]
GO = "/pscratch/sd/j/jjchaves/out_DESI_DR1/DESIY1_QMLE3__Karacayli2022/global_opt"
# DR1+hires posteriors whose extent the rays must cover (emulator of the chain: folder)
POSTERIORS = {"forest_mpg7": f"{GO}/forest_mpg7/chain_1", "forest_mpg_gp": f"{GO}/forest_mpg_gp/chain_4"}


def run(cmd, log=None):
    env = dict(os.environ, JAX_PLATFORMS="cpu", OMP_NUM_THREADS="4",
               XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=4")
    print("+", " ".join(cmd), flush=True)
    with open(log, "w") if log else open(os.devnull, "w") as f:
        rc = subprocess.call(cmd, cwd=CUP1D, env=env, stdout=f if log else None, stderr=subprocess.STDOUT if log else None)
    if rc:
        print(f"  exit {rc}" + (f", see {log}" if log else ""), flush=True)
    return rc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--steps", nargs="+", default=["accuracy", "extrapolation", "derivatives", "rays", "minimizers", "blob", "report"])
    p.add_argument("--title", default=None)
    p.add_argument("--idea", default="")
    a = p.parse_args()
    d = OUT / a.label
    (d / "logs").mkdir(parents=True, exist_ok=True)
    if "accuracy" in a.steps:
        run([PY, str(HERE / "accuracy.py"), a.label])
    if "extrapolation" in a.steps:
        run([PY, str(HERE / "extrapolation.py"), a.label], log=d / "logs" / "extrapolation.log")
    if "derivatives" in a.steps:
        run([PY, str(HERE / "derivatives.py"), a.label])
    if "rays" in a.steps:
        for emu, chain in POSTERIORS.items():
            if not (Path(chain) / "sampler_results.npy").exists():
                print(f"  rays: no chain yet for {emu} ({chain})"); continue
            others = [x for x in dict.fromkeys(REFS + [a.label]) if x != emu]
            run([PY, str(CUP1D / "scripts/validation/emulator_rays/rays.py"), chain, "--out", str(d / f"rays_{emu}"),
                 "--emulators", *others], log=d / "logs" / f"rays_{emu}.log")
    if "minimizers" in a.steps:
        run([PY, str(HERE / "minimizers.py"), a.label])
    if "blob" in a.steps:  # needs the configurations written by the minimizers step
        run([PY, str(HERE / "blob_profile.py"), a.label], log=d / "logs" / "blob_profile.log")
    if "report" in a.steps:
        cmd = [PY, str(HERE / "report.py"), a.label, "--idea", a.idea]
        if a.title:
            cmd += ["--title", a.title]
        run(cmd)


if __name__ == "__main__":
    main()
