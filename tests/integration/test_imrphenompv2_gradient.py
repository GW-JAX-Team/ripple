"""IMRPhenomPv2 models: gradients stay finite where an in-plane spin is exactly zero."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import ripplegw

jax.config.update("jax_enable_x64", True)

_IN_PLANE = ("s1_x", "s1_y", "s2_x", "s2_y")
_ZERO_PATTERNS = (
    ("s1_x",),
    ("s1_x", "s2_x"),
    ("s1_x", "s1_y"),
    ("s2_x", "s2_y"),
    _IN_PLANE,
)


@pytest.fixture(
    scope="module",
    params=[
        pytest.param(("IMRPhenomPv2", 21.3, 0.23, {}), id="IMRPhenomPv2"),
        pytest.param(
            (
                "IMRPhenomPv2_NRTidalv2",
                1.2,
                0.241,
                {"lambda_1": 450.0, "lambda_2": 30.0},
            ),
            id="IMRPhenomPv2_NRTidalv2",
        ),
    ],
)
def model(request):
    name, M_c, eta, tidal = request.param
    wf = ripplegw.waveform(name, f_ref=20.0)
    point = {
        "M_c": M_c,
        "eta": eta,
        "s1_x": 0.13,
        "s1_y": -0.21,
        "s1_z": 0.15,
        "s2_x": 0.17,
        "s2_y": 0.31,
        "s2_z": -0.12,
        "d_L": 440.0,
        "phase_c": 0.6,
        "iota": 0.83,
        **tidal,
    }
    params = {k: jnp.asarray(point[k]) for k in wf.parameter_names}
    axis = jnp.linspace(23.0, 1011.0, 8)

    def loss(p):
        out = wf(axis, p)
        # A complex weight keeps the phase in the loss and its scale near one.
        return 1e23 * jnp.sum(jnp.real(out["p"] + (0.3 + 0.7j) * out["c"]))

    return jax.jit(loss), jax.jit(jax.grad(loss)), jax.jit(jax.jacfwd(loss)), params


def _with(params, **values):
    return {k: jnp.asarray(values.get(k, v)) for k, v in params.items()}


@pytest.mark.slow
def test_grad_is_finite_at_zero_in_plane_spin(model):
    _, grad, jacfwd, params = model
    for zeros in _ZERO_PATTERNS:
        point = _with(params, **dict.fromkeys(zeros, 0.0))
        reverse, forward = grad(point), jacfwd(point)
        for key in params:
            assert jnp.isfinite(reverse[key]), f"grad w.r.t. {key!r} at {zeros} = 0"
            np.testing.assert_allclose(
                forward[key], reverse[key], rtol=1e-10, atol=1e-10
            )
        assert abs(reverse["phase_c"]) > 1e-3

    aligned = _with(params, **dict.fromkeys(_IN_PLANE, 0.0))
    reverse = grad(aligned)
    for key in _IN_PLANE:
        assert reverse[key] == 0.0
    for iota in (0.0, jnp.pi):
        point = _with(aligned, iota=iota)
        reverse, forward = grad(point), jacfwd(point)
        for key in params:
            assert jnp.isfinite(reverse[key]) and jnp.isfinite(forward[key])


@pytest.mark.slow
def test_grad_matches_finite_differences_with_one_precessing_body(model):
    loss, grad, _, params = model
    for x, y in (("s1_x", "s1_y"), ("s2_x", "s2_y")):
        point = _with(params, **{x: 0.0, y: 0.0})
        reverse = grad(point)
        step = 1e-6
        for key in (x, y):
            plus, minus = _with(point, **{key: step}), _with(point, **{key: -step})
            central = (loss(plus) - loss(minus)) / (2 * step)
            np.testing.assert_allclose(reverse[key], central, rtol=2e-5, atol=2e-5)
            for nearby in (plus, minus):
                np.testing.assert_allclose(
                    grad(nearby)[key], reverse[key], rtol=2e-4, atol=2e-5
                )


@pytest.mark.slow
def test_aligned_phase_gradient_is_continuous(model):
    _, grad, _, params = model
    aligned = _with(params, **dict.fromkeys(_IN_PLANE, 0.0))
    phase_gradient = grad(aligned)["phase_c"]
    for spin in (-1e-5, 1e-5):
        near = grad(_with(aligned, s1_x=spin))["phase_c"]
        np.testing.assert_allclose(near, phase_gradient, rtol=2e-4)
