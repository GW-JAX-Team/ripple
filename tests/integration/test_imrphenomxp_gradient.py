"""IMRPhenomXP: gradients stay finite where the MSA cos(theta_LJ) is clipped to 1."""

import jax
import jax.numpy as jnp
import pytest

jax.config.update("jax_enable_x64", True)


@pytest.mark.slow
def test_grad_is_finite_where_costhetaLJ_is_clipped(compiled_model):
    """At this precessing BNS point the unclipped cos(theta_LJ) exceeds 1 for 1391-1492 Hz (f_ref = 20 Hz)."""
    jitted, wf = compiled_model("IMRPhenomXP", f_ref=20.0)
    point = {
        "M_c": 1.31334,
        "eta": 0.21978,
        "s1_x": 0.03497,
        "s1_y": 0.05312,
        "s1_z": -0.02061,
        "s2_x": 0.1423,
        "s2_y": 0.26444,
        "s2_z": -0.01087,
        "d_L": 406.85848,
        "phase_c": 5.59201,
        "iota": 0.32416,
    }
    params = {k: jnp.asarray(point[k]) for k in wf.parameter_names}
    axis = jnp.array([20.0, 1400.0, 1440.0, 1480.0])

    def loss(p):
        out = jitted(axis, p)
        # Real and imaginary parts, so that the phase enters the loss.
        return jnp.sum(jnp.real(out["p"]) + jnp.imag(out["c"]))

    for key, g in jax.grad(loss)(params).items():
        assert jnp.isfinite(g), f"grad w.r.t. {key!r} is non-finite for IMRPhenomXP"
