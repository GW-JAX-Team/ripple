"""NRTidalv3 models: gradients stay finite where the Planck tapers start and end."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from ripplegw.conversions import Mc_eta_to_ms
from ripplegw.waveforms.cbc.IMRPhenom_NRTidal.NRTidalv3_utils import (
    _get_merger_frequency,
)
from tests.helpers.params import canonical_params


@pytest.mark.slow
@pytest.mark.parametrize("name", ["IMRPhenomXAS_NRTidalv3", "IMRPhenomXP_NRTidalv3"])
def test_grad_is_finite_around_taper_edges(name, compiled_model):
    """Differentiate the strain on a 0.01 Hz grid around all four taper edges."""
    jitted, wf = compiled_model(name)
    params = canonical_params(wf)
    m1, m2 = Mc_eta_to_ms(jnp.array([params["M_c"], params["eta"]]))
    theta = jnp.array(
        [m1, m2, params["s1_z"], params["s2_z"], params["lambda_1"], params["lambda_2"]]
    )
    f_merger = float(_get_merger_frequency(theta))
    # The amplitude taper spans 1.0-1.2 f_merger and the phase blend 1.15-1.35 f_merger.
    # A naive exp(z) overflows within about width / 710 = 0.2 f_merger / 710 above an edge (0.5 Hz here).
    edges = f_merger * np.array([1.0, 1.15, 1.2, 1.35])
    axis = jnp.asarray(
        np.sort(
            np.concatenate(
                [
                    [20.0, 1.5 * f_merger],
                    *(edge + np.linspace(-0.1, 0.9, 101) for edge in edges),
                ]
            )
        )
    )

    def loss(p):
        out = jitted(axis, p)
        # Real and imaginary parts, so that the phase enters the loss.
        return jnp.sum(jnp.real(out["p"]) + jnp.imag(out["c"]))

    for key, g in jax.grad(loss)(params).items():
        assert jnp.isfinite(g), f"grad w.r.t. {key!r} is non-finite for {name}"
