"""Resolve a YAML suite and optionally draw prior points and evaluate the forward likelihood."""
import argparse
import json
from pathlib import Path
import numpy as np
from cup1d import Analysis, Args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", type=Path, nargs="+")
    parser.add_argument("--draws", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--output", type=Path, default=Path("forward_checks"))
    options = parser.parse_args()
    for path in options.configs:
        args = Args.from_yaml(path, verbose=False)
        print(path, args.data_label, args.emulator_label)
        if not options.draws:
            continue
        from cup1d.numerics import get_backend
        from cup1d.numerics.likelihood import build_log_density, prepare_likelihood
        import jax

        jax.config.update("jax_enable_x64", True)
        like = Analysis(args, create_output=False).like
        backend = get_backend("jax")
        prepared = prepare_likelihood(like, backend)
        evaluate, physical = build_log_density(prepared, backend)
        check = jax.jit(lambda u: evaluate(physical(u)))
        rng = np.random.default_rng(options.seed)
        draws = rng.random((options.draws, len(prepared.names)))
        theta = np.array(physical(draws))
        for i in range(len(prepared.names)):
            if like.Gauss_priors is not None and np.isfinite(like.Gauss_priors[i]):
                from scipy.stats import truncnorm

                lo, hi = prepared.lower[i], prepared.upper[i]
                mu, sig = like.Gauss_priors_mean[i], like.Gauss_priors[i]
                theta[:, i] = truncnorm.ppf(draws[:,i], (lo-mu)/sig, (hi-mu)/sig, loc=mu, scale=sig)
                draws[:, i] = (theta[:, i]-lo)/(hi-lo)
        results = {}
        for start in range(0, len(draws), 32):
            out = check(draws[start:start+32])
            for key, value in out.items():
                if hasattr(value,"shape") and value.ndim and len(value) == len(draws[start:start+32]):
                    results.setdefault(key, []).append(np.asarray(value))
            for family in ("blob", "emulator_inputs"):
                for key, value in out[family].items():
                    results.setdefault(f"{family}_{key}", []).append(np.asarray(value))
        arrays = {key:np.concatenate(value) for key,value in results.items()}
        options.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(options.output/f"{path.stem}.npz", names=prepared.names,
                           physical=theta, cube=draws, **arrays)
        print(json.dumps({key:float(arrays[key].mean()) for key in ("support","in_hull","p1d_valid")}))


if __name__ == "__main__":
    main()
