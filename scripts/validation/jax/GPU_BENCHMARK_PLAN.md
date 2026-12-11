# GPU benchmark plan (Perlmutter, to run at NERSC)

Status: plan only; nothing here has been run.

CPU reference (laptop, 14 of 16 cores, float64, 2026-12-11; jax 0.12.1): JAX value 4.7 ms (NumPy 70 ms); value + reverse gradient 11.8 ms; residual + `jacfwd` Jacobian (802 x 53) 97 ms; batch of 64 in 61 ms, of 512 in 441 ms (0.86 ms per point); compilation 1.5-4.3 s per function; peak RSS 2.07 GB. Least-squares minimization 21-41 s. emcee about 0.7 s per step with 530 walkers. NUTS on the mpg_central mock: 4 x (1000 + 2000) draws in 6104 s.

## Questions to answer

1. Does the JAX likelihood give the same numbers on an A100 in float64? Reductions run in a different order on GPU, so expect agreement to about 1e-10 in chi2, not bit-identical results.
2. How much faster is it per evaluation, per gradient, per Jacobian and per batch point?
3. Is the end-to-end gain real for the three uses: the least-squares minimizer (serial, small Jacobians), emcee (batch of about 530 walkers per step) and NUTS (serial gradients)?
4. Is one GPU better than one 128-core CPU node, given the CPU node's cost in NERSC hours?

## Environment

- Perlmutter GPU node (4 × A100 40 GB; FP64 9.7 TFLOP/s per GPU). Use 1 GPU per process unless step 5 says otherwise.
- Env `lace` with `pip install "jax[cuda12]==0.12.1" numpyro==0.22.0` (done 2026-12-11) and the editable installs of LaCE, ForestFlow and cup1d. pip's JAX brings its own CUDA and cuDNN: load no `cudatoolkit`/`cudnn` module (NERSC Python docs). Record the three SHAs and the `jax`/`jaxlib` and CUDA versions.
- Set `JAX_ENABLE_X64=1`. Set `XLA_PYTHON_CLIENT_PREALLOCATE=false` (or `XLA_PYTHON_CLIENT_MEM_FRACTION=0.8`) so memory use is measurable.
- Do not set `--xla_force_host_platform_device_count`: `data_sampler.py` sets it for CPU NUTS chains. On GPU, use `chain_method: vectorized` or one chain per GPU.
- Check the device: `python -c "import jax; print(jax.devices())"` must list `cuda` devices.

## Steps

1. **Correctness on GPU** (debug QOS, about 15 min):
   - `pytest -q tests/test_jax_likelihood.py` (JAX chi2 equals the NumPy baseline chi2).
   - `python scripts/validation/jax/t10_mock_check.py out.json`: support decisions must match exactly, with max |Δ ln P| < 1e-6.
   - `python scripts/validation/jax/t0_reference.py scripts/validation/jax/t0_reference.json --verify`: NumPy only; it checks that the install is the right one.
   - Initial chi2 from `CompiledResiduals`: must equal 802.2335942886596 to about 1e-9.
2. **Micro-benchmarks:** `python scripts/validation/jax/t10_validation.py gpu_perf.json performance`.
   - It reports value, value + gradient, residual + Jacobian, and batches of 8/64/512 with compilation reported separately.
   - Before running, extend the batch list to 2048 and 8192: a GPU only pays off for large batches.
   - Record `jax.devices()` and peak GPU memory (`jax.devices()[0].memory_stats()`).
3. **Minimizer:** `python scripts/validation/jax/t7_minimizer_benchmark.py gpu_t7.json` (JAX rows only matter). Expect a small gain at most: the solver is serial, and the 802 × 53 Jacobian is small.
4. **emcee:**
   - `python scripts/validation/jax/t10_validation.py gpu_emcee.json emcee`: same seed, so the chain must be identical, or identical up to rounding, to the CPU chain.
   - Time 200 steps of `configs/hires/hires_forestflow_jax.yaml` with `--stage sample --n_steps 200` and compare seconds per step with CPU (about 0.5 s per step for 530 walkers).
   - Try `mcmc.n_walkers` 20 and 40 per parameter. Larger ensembles cost almost nothing extra on GPU and shorten the wall time to a fixed ESS.
5. **NUTS (mock only; it fails its gates on the data):**
   - Run `configs/mocks/mpg_central/DESIY1_QMLE3__Karacayli2022_forest_mpg_gp_nuts.yaml` with `nuts.chain_method: vectorized` and 4 chains on 1 GPU.
   - Compare the wall time with the CPU run (6104 s) and ESS per second for Δ²★ and n★.
   - Optionally try 4 chains on 4 GPUs with `parallel`.
6. **CPU reference on the same machine type:** repeat steps 2–4 on a Perlmutter CPU node with 126 threads, so the comparison is per node-hour rather than against the laptop.

## Deliverable

`GPU_REPORT.md` with:
- versions and SHAs;
- the correctness results (max |Δ ln P|, chi2 at the start, support agreement);
- a table of times per call and per batch point (CPU laptop, CPU node, GPU), with compilation times separate;
- end-to-end minimizer, emcee seconds per step and NUTS ESS per second;
- a recommendation: which runs should use GPU nodes, and whether a GPU-friendly emcee setting (more walkers) should become a documented option.

## Risks to check

- float64 on GPU is slower than float32 but required: never enable float32 for the likelihood.
- First-call compilation (about 2–5 s on CPU) may be longer on GPU. It only matters for short jobs.
- The fine-grid spline and rebinning matrices (up to 3080 × 64 per redshift) and the 15 hull matrices should fit easily. Watch memory for batches of 8192 (P3D on 64 × 64 nodes × 11 z × 64 k per point).
- The CPU-only `XLA_FLAGS` device-count trick in `data_sampler.py` must stay harmless on GPU nodes (step 5 checks this).
