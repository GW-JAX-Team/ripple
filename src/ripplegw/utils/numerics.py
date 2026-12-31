"""Numerical helpers with finite derivatives at the edges of their domain."""

import jax.numpy as jnp

from ripplegw.typing import FloatLike


def safe_sqrt(x: FloatLike) -> FloatLike:
    """Square root with a finite derivative at and below zero.

    For the mass difference ``sqrt(1 - 4 * eta)`` the zero derivative is a convention: at
    exactly equal mass, derivatives with respect to eta are finite but not the true values.

    Args:
        x (FloatLike): Argument.

    Returns:
        FloatLike: ``sqrt(x)`` where ``x > 0``, else the square root of the smallest positive normal number of the dtype, with zero derivative.
    """
    positive = x > 0.0
    floor = jnp.sqrt(jnp.finfo(jnp.result_type(x, float)).tiny)
    return jnp.where(positive, jnp.sqrt(jnp.where(positive, x, 1.0)), floor)
