"""Unit checks for IMRPhenomXPHM helpers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    MODES,
    IMRPhenomXWignerdCoefficients_cosbeta,
    generate_xphm,
    generate_xphm_modes,
)

jax.config.update("jax_enable_x64", True)


def _half_angles_of_clipped(x):
    """The half angles of cos(beta), clipped to [-1, 1] as the MSA angles are."""
    return jnp.stack(IMRPhenomXWignerdCoefficients_cosbeta(jnp.clip(x, -1.0, 1.0)))


@pytest.mark.parametrize(
    "x", [-1.0001, -1.0, -1.0 + 1e-12, 0.3, 1.0 - 1e-12, 1.0, 1.0 + 4e-8]
)
def test_cosbeta_value_and_gradient_at_and_near_the_ends(x):
    """Half-angle values are sqrt(|1 +- cos(beta)| / 2) and their gradients stay finite at cos(beta) = +-1."""
    c = jnp.clip(x, -1.0, 1.0)
    expected = jnp.stack(
        [jnp.sqrt(jnp.abs(1.0 + c) / 2.0), jnp.sqrt(jnp.abs(1.0 - c) / 2.0)]
    )
    np.testing.assert_allclose(
        _half_angles_of_clipped(x), expected, rtol=1e-15, atol=1e-150
    )
    grad = jax.jacrev(_half_angles_of_clipped)(jnp.asarray(x))
    assert np.all(np.isfinite(grad)), f"non-finite gradient {grad} at cos(beta) = {x}"
    if abs(x) > 1.0:
        np.testing.assert_array_equal(grad, 0.0)
    elif abs(x) < 1.0:
        np.testing.assert_allclose(
            grad, jnp.array([0.25, -0.25]) / expected, rtol=1e-12
        )


_generate = jax.jit(generate_xphm, static_argnums=12)
_generate_modes = jax.jit(generate_xphm_modes, static_argnums=12)


@pytest.mark.parametrize("phase", [0.3, 1.7, 4.0])
def test_modes_carry_the_reference_phase_as_a_factor(phase):
    """At a fixed geometry the modes at zero phase give the full waveform at any reference phase."""
    f = jnp.arange(20.0, 1024.0, 0.5)
    chi1, chi2 = 0.7 * np.exp(0.4j), 0.3 * np.exp(2.1j)

    def spins(phi):
        a, b = chi1 * np.exp(-1j * phi), chi2 * np.exp(-1j * phi)
        return a.real, a.imag, 0.2, b.real, b.imag, -0.1

    modes = _generate_modes(36.0, 29.0, *spins(0.0), 400.0, 1.1, 0.0, f, 20.0)
    full = _generate(36.0, 29.0, *spins(phase), 400.0, 1.1, phase, f, 20.0)
    factor = np.exp(1j * phase * np.array([m for _, m in MODES]))
    for pieces, expected in zip(modes, full, strict=True):
        assert pieces.shape == (len(MODES), len(f))
        assert np.all(np.max(np.abs(pieces), axis=1) > 1e-26)
        np.testing.assert_allclose(
            factor @ pieces,
            expected,
            rtol=0.0,
            atol=1e-10 * np.max(np.abs(expected)),
        )
