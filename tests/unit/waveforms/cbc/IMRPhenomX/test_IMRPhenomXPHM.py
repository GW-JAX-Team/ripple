"""Unit checks for IMRPhenomXPHM helpers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    IMRPhenomXWignerdCoefficients_cosbeta,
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
