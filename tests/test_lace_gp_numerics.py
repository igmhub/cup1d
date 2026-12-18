"""The array LaCE GP (cup1d.numerics.lace_gp) reproduces LaCE's lace_mpg P1D."""
import numpy as np


def test_lace_gp_matches_lace():
    from lace.emulator import emulator_manager

    from cup1d.numerics import lace_gp

    emulator = emulator_manager.set_emulator(emulator_label="CH24_mpgcen_gpr")
    rng = np.random.default_rng(0)
    n_batch, n_z, n_k = 5, 4, 30
    # inputs over +-1.5 standard deviations: both mean-flux experts and their overlap
    inputs = emulator.xscalings_mean + emulator.xscalings_std * rng.uniform(-1.5, 1.5, (n_batch, n_z, 6))
    k = np.exp(np.linspace(np.log(0.05), np.log(4.2), n_k))[None, :] * np.linspace(0.9, 1.1, n_z)[:, None]
    model = {name: inputs[..., i].reshape(-1) for i, name in enumerate(emulator.emu_params)}
    expected = emulator.emulate_p1d_Mpc(model, np.repeat(k[None], n_batch, 0).reshape(-1, n_k))

    state = lace_gp.lace_gp_state(emulator)
    grid, tables = lace_gp.normalization_tables(emulator, k)
    coefficients = lace_gp.evaluate_coefficients(inputs, state)
    p1d = np.exp(np.einsum("bzc,zkc->bzk", coefficients, lace_gp.basis_matrix(k, state.kmax_Mpc)))
    p1d = p1d * lace_gp.normalization(inputs[..., emulator.emu_params.index("mF")], grid, tables)
    np.testing.assert_allclose(p1d.reshape(expected.shape), expected, rtol=1e-10)
