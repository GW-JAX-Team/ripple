"""NRTidalv3 helpers: values and gradients of the Planck window ``general_planck_taper``."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from ripplegw.waveforms.cbc.IMRPhenom_NRTidal.NRTidalv3_utils import (
    general_planck_taper,
)

# The amplitude-taper window in units of f_merger, and the same scale in Mf.
WINDOWS = [(1.0, 1.2), (0.0132, 0.0158)]
FRACTIONS = (1e-8, 1e-6, 1e-4)

value_and_grads = jax.jit(
    jax.vmap(
        jax.value_and_grad(general_planck_taper, argnums=(0, 1, 2)),
        in_axes=(0, None, None),
    )
)


def _plain_taper(x, y1, y2):
    return 1.0 / (jnp.exp((y2 - y1) / (x - y1) + (y2 - y1) / (x - y2)) + 1.0)


def _assert_finite(x, grads):
    for g, name in zip(grads, ("x", "y1", "y2")):
        bad = x[~np.isfinite(g)]
        assert bad.size == 0, f"d/d{name} is non-finite at {bad}"


@pytest.mark.parametrize(("y1", "y2"), WINDOWS)
@pytest.mark.parametrize("edge", ["start", "end"])
def test_value_and_gradients_are_finite_near_edges(y1, y2, edge):
    # A naive exp(z) overflows within about width / 710 above either edge.
    width = y2 - y1
    offsets = np.array([s * f for f in FRACTIONS for s in (-1.0, 1.0)])
    x = (y1 if edge == "start" else y2) + width * offsets
    value, grads = value_and_grads(jnp.asarray(x), y1, y2)
    assert np.all((value >= 0.0) & (value <= 1.0))
    _assert_finite(x, grads)


@pytest.mark.parametrize(("y1", "y2"), WINDOWS)
@pytest.mark.parametrize("edge", ["start", "end"])
def test_gradients_are_finite_on_a_fine_scan_across_each_edge(y1, y2, edge):
    width = y2 - y1
    x = (y1 if edge == "start" else y2) + width * np.linspace(-2e-3, 2e-3, 4001)
    _, grads = value_and_grads(jnp.asarray(x), y1, y2)
    _assert_finite(x, grads)


@pytest.mark.parametrize(("y1", "y2"), WINDOWS)
def test_gradients_are_finite_in_float32(y1, y2):
    # exp overflows above 88 in float32, so the exponent cap must follow the precision.
    width = y2 - y1
    x = np.concatenate([e + width * np.linspace(-2e-3, 2e-3, 4001) for e in (y1, y2)])
    value, grads = value_and_grads(
        jnp.asarray(x, jnp.float32), jnp.float32(y1), jnp.float32(y2)
    )
    assert value.dtype == jnp.float32
    _assert_finite(x, grads)


@pytest.mark.parametrize(("y1", "y2"), WINDOWS)
def test_zero_up_to_y1_and_one_from_y2(y1, y2):
    # Same edges as LAL's PlanckTaper: t <= t1 gives 0 and t >= t2 gives 1.
    width = y2 - y1
    below = np.array([y1 - width, y1 - 1e-8 * width, y1])
    above = np.array([y2, y2 + 1e-8 * width, y2 + width])
    for x, expected in ((below, 0.0), (above, 1.0)):
        value, grads = value_and_grads(jnp.asarray(x), y1, y2)
        np.testing.assert_array_equal(value, expected)
        for g in grads:
            np.testing.assert_array_equal(g, 0.0)


@pytest.mark.parametrize(("y1", "y2"), WINDOWS)
def test_matches_plain_formula_in_interior(y1, y2):
    # The first points have exponents of about 670 and 200, where the taper is 8e-290 and 4e-87.
    fractions = np.concatenate([[0.0015, 0.005], np.linspace(0.02, 0.98, 49)])
    x = jnp.asarray(y1 + (y2 - y1) * fractions)
    value, grads = value_and_grads(x, y1, y2)
    expected_value, expected_grads = jax.vmap(
        jax.value_and_grad(_plain_taper, argnums=(0, 1, 2)), in_axes=(0, None, None)
    )(x, y1, y2)
    np.testing.assert_allclose(value, expected_value, atol=0.0, rtol=1e-12)
    for g, expected in zip(grads, expected_grads):
        np.testing.assert_allclose(
            g, expected, atol=1e-12 * np.max(np.abs(expected)), rtol=1e-12
        )
