import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

from ripplegw.utils.numerics import safe_sqrt


@pytest.mark.parametrize("x", [0.25, 1.0, 3.0])
def test_safe_sqrt_matches_sqrt_for_positive_input(x):
    assert safe_sqrt(jnp.asarray(x)) == jnp.sqrt(x)
    assert jax.grad(safe_sqrt)(jnp.asarray(x)) == jax.grad(jnp.sqrt)(jnp.asarray(x))


@pytest.mark.parametrize("x", [0.0, -1e-17])
def test_safe_sqrt_is_floored_with_zero_gradient_at_and_below_zero(x):
    assert safe_sqrt(jnp.asarray(x)) == jnp.sqrt(jnp.finfo(jnp.float64).tiny)
    assert jax.grad(safe_sqrt)(jnp.asarray(x)) == 0.0
