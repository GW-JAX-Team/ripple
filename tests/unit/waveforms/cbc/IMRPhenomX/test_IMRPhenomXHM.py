import jax.numpy as jnp
import pytest

from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXHM import (
    XLALSimIMRPhenomXHMGethlmModes,
    build_pWF22,
)


def _modes(m1, m2, chi1z, chi2z, mf):
    pWF22 = build_pWF22(m1, m2, chi1z, chi2z, 20.0)
    modes = [(2, 1), (3, 3), (3, 2), (4, 4)]
    return XLALSimIMRPhenomXHMGethlmModes(mf, pWF22, 0.3, modes)


@pytest.mark.slow
@pytest.mark.parametrize(
    "binary, mode, mf",
    [
        ((54.117, 48.5, -0.438, -0.768), (2, 1), 0.00661),
        ((39.807, 38.452, -0.984, 0.38), (3, 3), 0.030074),
    ],
)
def test_negative_amplitude_is_clamped(binary, mode, mf):
    h = _modes(*binary, jnp.append(jnp.linspace(0.005, 0.3, 300), mf))[mode]
    assert jnp.abs(h[-1]) < 1e-9 * jnp.abs(h).max()


@pytest.mark.slow
@pytest.mark.parametrize(
    "binary, mf",
    [
        ((40.0, 30.0, 0.2, 0.1), [0.1, 0.299, 0.301, 0.35]),
        ((30.0, 25.0, 0.995, 0.995), [0.1, 0.329, 0.331, 0.35]),
    ],
)
def test_modes_end_at_fcut(binary, mf):
    modes = _modes(*binary, jnp.array(mf))
    for h in modes.values():
        assert jnp.all(h[:2] != 0)
        assert jnp.all(h[2:] == 0)
