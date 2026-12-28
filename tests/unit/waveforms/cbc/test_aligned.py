"""Small regression cases for the aligned waveform interface."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ripplegw.waveforms.cbc.aligned import aligned_parts, relative_strain


@pytest.mark.parametrize("tidal", [False, True])
def test_sparse_matches_dense(tidal):
    """Preserve the dense cutoff across a sparse first interval and singleton edges."""
    with jax.enable_x64():
        p = jnp.array(
            [1.19, 0.248, 0.03, -0.02, 300, 500, 94, 0.001, 0.2]
            if tidal
            else [28, 0.245, 0.1, -0.2, 500, 0.001, 0.2]
        )
        f = jnp.array(
            [
                20.0,
                20.25,
                100.0,
                330.0,
                590.0,
                610.0,
                620.0,
                650.0,
                1200.0,
                1800.0,
                2300.0,
            ]
        )
        ref = aligned_parts(f, p, 20.0, backend="reference")
        if not tidal:
            # At 610 Hz the real grid still has support. Inferring 80 Hz
            # from the first two edges would move the snapped cutoff to 560.
            assert ref[0][5] > 0
            assert ref[0][7] == 0
            assert aligned_parts(f[jnp.array([0, 2, 5])], p, 20.0)[0][-1] == 0
        for idx in (jnp.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 10]), jnp.array([5])):
            parts = aligned_parts(f[idx], p, 20.0, delta_f=0.25)
            for x, y in zip(parts, ref, strict=True):
                np.testing.assert_allclose(x, y[idx], rtol=1e-10, atol=0.0)
        with pytest.raises(ValueError, match="delta_f"):
            aligned_parts(f[:1], p, 20.0)


def test_relative_precision():
    """Subtract in double precision before narrowing and expose zero support."""
    with jax.enable_x64():
        ref = (jnp.array([1e-24, 0.0]), jnp.array([1e5, 1.0]))
        val = (jnp.array([2e-24, 1e-24]), ref[1] + 1e-5)
        for mixed in (False, True):
            ratio, valid = relative_strain(val, ref, mixed=mixed)
            assert ratio.dtype == (jnp.complex64 if mixed else jnp.complex128)
            np.testing.assert_array_equal(valid, [True, False])
            np.testing.assert_allclose(
                ratio[0], 2 * np.exp(1j * 1e-5), atol=0.0, rtol=1e-7
            )
            assert ratio[1] == 0


@pytest.mark.parametrize("backend", ["reference", "shared"])
def test_mode_derivatives(backend):
    """Check time and distance derivatives against analytic strain factors."""
    with jax.enable_x64():
        f = jnp.array([20.0, 25.0, 30.0, 35.0])
        p = jnp.array([28.0, 0.245, 0.1, -0.2, 500.0, 0.001, 0.2])

        def strain(ext):
            a, phi = aligned_parts(
                f, jnp.concatenate([p[:4], ext]), 20.0, backend=backend
            )
            return a * jnp.exp(1j * phi)

        h, tangent = jax.jvp(strain, (p[4:],), (jnp.array([1.0, 1.0, 0.0]),))
        np.testing.assert_allclose(
            tangent.real, ((-1 / p[4] - 2j * jnp.pi * f) * h).real, rtol=1e-10, atol=0.0
        )
        np.testing.assert_allclose(
            tangent.imag, ((-1 / p[4] - 2j * jnp.pi * f) * h).imag, rtol=1e-10, atol=0.0
        )


def test_large_relative_phase():
    """Large differences need range reduction before conversion to float32."""
    with jax.enable_x64():
        a = jnp.ones(1)
        p = jnp.array([12000.123456])
        ratio, valid = relative_strain((a, p), (a, 0 * p), mixed=True)
        assert bool(valid[0])
        np.testing.assert_allclose(
            ratio, np.exp(1j * np.asarray(p)), rtol=3e-7, atol=0.0
        )


def test_low_precision_tables_rejected(monkeypatch):
    """Late x64 activation cannot restore precision lost on import."""
    from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD_utils as tables

    with jax.enable_x64():
        monkeypatch.setattr(
            tables,
            "PhenomD_coeff_table",
            tables.PhenomD_coeff_table.astype(jnp.float32),
        )
        with pytest.raises(RuntimeError, match="JAX_ENABLE_X64"):
            aligned_parts(
                jnp.array([20.0, 20.25]),
                jnp.array([28.0, 0.245, 0.0, 0.0, 500.0, 0.0, 0.0]),
                20.0,
            )


@pytest.mark.parametrize("tidal", [False, True])
def test_matches_public_generator(tidal):
    """The reference split must reconstruct the existing public complex mode."""
    from ripplegw.waveforms.cbc.IMRPhenom_NRTidal.IMRPhenomD_NRTidalv2 import (
        gen_IMRPhenomD_NRTidalv2,
    )
    from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD import gen_IMRPhenomD

    with jax.enable_x64():
        f = jnp.arange(20.0, 2520.0, 50.0)
        ext = [101.0, 0.002, 0.12]
        if tidal:
            p = jnp.array([1.23, 0.24, 0.01, -0.01, 400.0, 600.0, *ext])
            expected = gen_IMRPhenomD_NRTidalv2(f, p, 20.0, use_lambda_tildes=False)
        else:
            p = jnp.array([28.0, 0.24, 0.01, -0.01, *ext])
            expected = gen_IMRPhenomD(f, p, 20.0)
        for backend in ("reference", "shared"):
            a, phi = aligned_parts(f, p, 20.0, backend=backend)
            np.testing.assert_allclose(
                a * jnp.exp(1j * phi), expected, rtol=1e-10, atol=0.0
            )


def test_bad_sparse_inputs():
    """Reject invalid mode, original spacing and array shape."""
    p = jnp.array([28.0, 0.245, 0.0, 0.0, 500.0, 0.0, 0.0])
    f = jnp.array([20.0, 30.0])
    with pytest.raises(ValueError, match="frequencies"):
        aligned_parts(f[:0], p, 20.0)
    with pytest.raises(ValueError, match="backend"):
        aligned_parts(f, p, 20.0, backend="auto")
    with pytest.raises(ValueError, match="dense grid"):
        aligned_parts(f, p, 20.0, backend="reference", delta_f=1.0)
    for df in (-1.0, 0.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="delta_f"):
            aligned_parts(f, p, 20.0, delta_f=df)
    with pytest.raises(TypeError, match="float64"):
        aligned_parts(f.astype(jnp.float32), p, 20.0)
    with pytest.raises(ValueError, match="matching"):
        relative_strain((f, f), (f, f[:1]))
    with pytest.raises(TypeError, match="float64"):
        relative_strain((f, f), (f, f.astype(jnp.float32)))


@pytest.mark.parametrize("tidal", [False, True])
def test_phase_without_amplitude(monkeypatch, tidal):
    """The time fit must retain phase and its derivatives without building amplitude."""
    from ripplegw.waveforms.cbc import aligned

    with jax.enable_x64():
        p = jnp.array(
            [1.19, 0.248, 0.03, -0.02, 300, 500, 94, 0.001, 0.2]
            if tidal
            else [28, 0.245, 0.1, -0.2, 500, 0.001, 0.2]
        )
        f = jnp.array([20.0, 21.0, 60.0, 100.0, 610.0, 1200.0])
        expected = aligned.aligned_parts(f, p, 20.0, delta_f=0.25)[1]

        def forbidden(*args, **kwargs):
            raise AssertionError("Amplitude work in phase evaluation")

        monkeypatch.setattr(aligned.d, "Amp", forbidden)
        monkeypatch.setattr(aligned.tidal, "get_tidal_amplitude", forbidden)
        value, derivative = jax.jvp(
            lambda dt: aligned.aligned_phase(f, p.at[-2].add(dt), 20.0, delta_f=0.25),
            (0.0,),
            (1.0,),
        )
        np.testing.assert_array_equal(value, expected)
        np.testing.assert_allclose(
            derivative[:4], -2 * np.pi * np.asarray(f[:4]), rtol=1e-13, atol=0.0
        )
