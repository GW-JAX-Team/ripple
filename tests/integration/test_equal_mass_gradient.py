"""Gradients at exactly equal mass, where the mass split sqrt(1 - 4 eta) is zero."""

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)

import ripplegw
from tests.helpers.grids import grid_for
from tests.helpers.marks import HIGHER_MODE_WAVEFORMS, slow_for
from tests.helpers.params import canonical_params

# Not finite at equal mass yet.
_STILL_NAN = {
    "IMRPhenomXHM",
    "IMRPhenomXP",
    "IMRPhenomXPHM",
    "IMRPhenomXP_NRTidalv3",
}
_WAVEFORMS = [
    n for n in ripplegw.list_waveforms(source_type="cbc") if n not in _STILL_NAN
]


@pytest.mark.parametrize("name", slow_for(_WAVEFORMS, HIGHER_MODE_WAVEFORMS))
def test_grad_is_finite_at_equal_mass(name, compiled_model):
    """eta = 0.25 exactly, with unequal and with equal aligned spins, batched as samplers do."""
    _, wf = compiled_model(name)
    axis = grid_for(name, small=True)
    points = [
        canonical_params(wf, eta=0.25),
        canonical_params(wf, eta=0.25, s1_z=0.3, s2_z=0.3),
    ]
    batch = {k: jnp.array([p[k] for p in points]) for k in points[0]}

    def loss(p):
        # Strain scaled to order one, as a likelihood weights it by 1/PSD.
        out = wf(axis, p)
        return 1e22 * jnp.sum(out["p"].real + out["c"].imag)

    grads = jax.jit(jax.vmap(jax.grad(loss)))(batch)
    for key, g in grads.items():
        assert jnp.all(jnp.isfinite(g)), f"grad w.r.t. {key!r} is non-finite for {name}"
