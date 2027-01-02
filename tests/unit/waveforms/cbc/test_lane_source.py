"""Tests of the native code generated from the traced IMRPhenomXPHM functions."""

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.special

from ripplegw.waveforms.cbc.IMRPhenomX import (
    LALSimIMRPhenomX_precession as precession,
)
from ripplegw.waveforms.cbc.IMRPhenomX import lane_source
from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    _coprecessing_modes,
    _twist_modes,
)

pytestmark = pytest.mark.skipif(shutil.which("c++") is None, reason="needs a compiler")

F_REF = 20.0
FREQUENCIES = np.array([20.0, 35.5, 90.0, 180.0, 260.0, 420.0, 900.0])
# Component masses, spins, distance in Mpc and inclination.
POINTS = np.array(
    [
        [36.0, 29.0, 0.3, -0.2, 0.4, 0.1, 0.5, -0.3, 410.0, 2.6],
        [60.0, 12.0, 0.6, 0.3, -0.5, -0.2, 0.1, 0.7, 900.0, 0.4],
        [20.0, 19.0, -0.1, 0.7, 0.1, 0.4, -0.4, 0.2, 200.0, 1.5],
        [45.0, 8.0, 0.02, 0.85, 0.3, 0.3, 0.3, -0.6, 1500.0, 1.1],
    ]
)
CALL = """
extern "C" int evaluate(const double* point, const double* f, int count, double* out) {
  using namespace lanes;
  V x[Kernel::parameters], kept[Kernel::size + 1], y[Kernel::outputs];
  for (int i = 0; i < Kernel::parameters; ++i)
    for (int k = 0; k < width; ++k) x[i][k] = point[(k % 2) * Kernel::parameters + i];
  Kernel::setup(x, kept);
  for (int n = 0; n < count; ++n) {
    Kernel::step(f[n], kept, y);
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < Kernel::outputs; ++i) out[(k * count + n) * Kernel::outputs + i] = y[i][k];
  }
  return Kernel::outputs;
}
"""


def _mf(p, f):
    return f[None] * precession.lal_mass_conventions(p[0], p[1])[-1] * precession.MTSUN


def modes(p, f):
    """Return the co-precessing modes, scaled to order one."""
    h = 1e22 * _coprecessing_modes(*p[:8], p[8], f[None], F_REF)[1][:, 0]
    return jnp.concatenate([h.real, h.imag])


def angles(p, f):
    """Return the angles alpha and epsilon and the cosine of beta for the four orders."""
    setup = precession.compute_msa_precession_setup(
        *p[:8], F_REF, jnp.asarray(0.3), jnp.asarray(0.2)
    )
    all_angles = [
        precession.compute_evolved_spin_given_setup(_mf(p, f), m, setup)
        for m in (1, 2, 3, 4)
    ]
    return jnp.stack([x[0] for angle in all_angles for x in angle])


def twist(p, f):
    """Return the plus and cross factors of modes of unit size, and the polarisation angle."""
    plus, cross, zeta = _twist_modes(
        _mf(p, f), *p[:8], 0.0, p[9], F_REF, jnp.ones((5, 1), dtype=complex)
    )
    return jnp.stack(
        [*plus[0].real, *plus[0].imag, *cross[0].real, *cross[0].imag, zeta]
    )


def _compiled(source, folder, call=CALL):
    """Compile generated code and return a function of a pair of points."""
    path = folder / "kernel.cc"
    path.write_text(f'#include "lanes.h"\n{source}\n{call}')
    include = Path(lane_source.__file__).parent
    subprocess.run(
        ["c++", "-std=c++17", "-O0", "-shared", "-fPIC", f"-I{include}"]
        + [str(path), "-o", str(folder / "kernel.so")],
        check=True,
    )
    library = ctypes.CDLL(str(folder / "kernel.so"))

    def evaluate(pair):
        out = np.empty(200 * len(FREQUENCIES) * 2)
        pair = np.ascontiguousarray(pair)
        size = library.evaluate(
            pair.ctypes.data_as(ctypes.c_void_p),
            FREQUENCIES.ctypes.data_as(ctypes.c_void_p),
            len(FREQUENCIES),
            out.ctypes.data_as(ctypes.c_void_p),
        )
        return out[: 2 * len(FREQUENCIES) * size].reshape(2, len(FREQUENCIES), size)

    return evaluate


def _portable(function):
    over_f = jax.vmap(function, in_axes=(None, 0))
    return np.asarray(jax.jit(jax.vmap(over_f, in_axes=(0, None)))(POINTS, FREQUENCIES))


@pytest.mark.parametrize("function", [modes, angles, twist])
def test_generated_code_matches_ripple(function, tmp_path):
    """The kernel agrees with the portable functions, and a changed term does not pass."""
    source = lane_source.source(function, POINTS.shape[1], "Kernel")
    expected = _portable(function)

    def error(text, name):
        folder = tmp_path / name
        folder.mkdir()
        evaluate = _compiled(text, folder)
        found = np.concatenate([evaluate(POINTS[:2]), evaluate(POINTS[2:])])
        assert found.shape == expected.shape
        return np.max(
            np.abs(found - expected) / np.abs(expected).max(axis=(1, 2), keepdims=True)
        )

    # The portable elliptic integral uses 1000 intervals, which limits the agreement of the angles.
    assert error(source, "right") < 1e-6
    setup, step = source.split("static void step")
    sums = list(re.finditer(r"= v\d+ (\+) v\d+;", step))
    place = sums[-1].start(1)
    changed = f"{setup}static void step{step[:place]}-{step[place + 1 :]}"
    assert error(changed, "wrong") > 1e-4


def twist_of(p, f, values):
    """Return the output of ``twist`` for the given angles, ordered as in ``angles``."""
    plus, cross, _ = _twist_modes(
        _mf(p, f), *p[:8], 0.0, p[9], F_REF, jnp.ones((5, 1), dtype=complex),
        lambda mf, setup: tuple(values.reshape(4, 3).T[:, :, None]),
    )  # fmt: skip
    return jnp.stack([*plus[0].real, *plus[0].imag, *cross[0].real, *cross[0].imag])


def test_inputs_at_each_frequency(tmp_path):
    """The step reads the inputs of the caller, and the angles of the twist can be replaced."""
    size = POINTS.shape[1]
    source = lane_source.source(angles, size, "Angles") + lane_source.source(
        twist_of, size, "Kernel", inputs=12
    )
    source = f"{source}\n#define STEP(f) Angles::setup(x, other); Angles::step(f, other, q); Kernel::step(f, kept, q, y)"
    call = CALL.replace(
        "y[Kernel::outputs];", "y[Kernel::outputs], q[12], other[Angles::size];"
    )
    evaluate = _compiled(
        source, tmp_path, call.replace("Kernel::step(f[n], kept, y)", "STEP(f[n])")
    )
    found = np.concatenate([evaluate(POINTS[:2]), evaluate(POINTS[2:])])
    expected = _portable(lambda p, f: twist_of(p, f, angles(p, f)))
    assert np.max(np.abs(found - expected)) < 1e-6 * np.abs(expected).max()
    # The angles matter: other values give another result.
    other = _portable(lambda p, f: twist_of(p, f, angles(p, f) + 0.01))
    assert np.max(np.abs(other - expected)) > 1e-3 * np.abs(expected).max()


def powers(p, f):
    """Return terms with roots, logarithms and quotients of products with the frequency."""
    x = p[0] * f
    y = p[2] * f  # Negative for one point.
    return jnp.stack(
        [
            jnp.cbrt(x) * p[1],
            jnp.cbrt(y),
            x ** (-7 / 3) + p[1] * x ** (2 / 3),
            y ** (1 / 3),
            jnp.sqrt(x / p[1]) / jnp.cbrt(x),
            jnp.log(x**2 / p[1]),
            (1 + x) / (p[1] * f**3),
            -jnp.abs(y) / 3.0,
            p[1] / jnp.cbrt(jnp.sqrt(x)),
        ]
    )


def test_powers_of_the_frequency_are_computed_once(tmp_path):
    """The step needs one cube root and one logarithm, and the values stay the same."""
    source = lane_source.source(powers, POINTS.shape[1], "Kernel")
    step = source.split("static void step")[1]
    assert [step.count(f"{name}(") for name in ("cbrt", "log")] == [1, 1]
    evaluate = _compiled(source, tmp_path)
    found = np.concatenate([evaluate(POINTS[:2]), evaluate(POINTS[2:])])
    expected = _portable(powers)
    assert np.isnan(expected).any()
    np.testing.assert_allclose(found, expected, rtol=1e-13, atol=0.0)


UNARY = {
    "sin": (np.sin, -1e4, 1e4),
    "cos": (np.cos, -1e4, 1e4),
    "tan": (np.tan, -1.5, 1.5),
    "atan": (np.arctan, -50, 50),
    "asin": (np.arcsin, -1, 1),
    "acos": (np.arccos, -1, 1),
    "exp": (np.exp, -700, 700),
    "log": (np.log, 1e-300, 1e3),
    "cbrt": (np.cbrt, -1e3, 1e3),
    "tanh": (np.tanh, -20, 20),
    "atanh": (np.arctanh, -0.99, 0.99),
}
BINARY = {
    "atan2": (np.arctan2, (-5, 5), (-5, 5)),
    "pow": (np.power, (1e-5, 1e5), (-6, 6)),
    "rem": (np.fmod, (-50, 50), (1, 7)),
    "ellint_F": (lambda x, k: scipy.special.ellipkinc(x, k * k), (-9, 9), (0, 0.999)),
}


def rotation(p, f):
    """Return a phase factor, which JAX writes as the exponential of complex(0 * x, x)."""
    y = jnp.exp(1j * p[0] * f) * (p[1] + 2j)
    return jnp.stack([y.real, y.imag])


def test_phase_factors_need_no_exponential(tmp_path):
    """A real part of exactly zero is dropped, and a phase that is not finite still gives NaN."""
    source = lane_source.source(rotation, 2, "Kernel")
    assert "sin(" in source and "exp(" not in source
    points = np.array([[0.013, 1.5], [np.inf, 1.5]])
    found = _compiled(source, tmp_path)(points)
    expected = np.exp(1j * points[0, 0] * FREQUENCIES) * (points[0, 1] + 2j)
    np.testing.assert_allclose(found[0] @ [1, 1j], expected, rtol=1e-13, atol=0.0)
    assert np.isnan(found[1]).all()


def test_vector_functions(tmp_path):
    """The functions of lanes.h agree with numpy and scipy, also at the special values."""
    calls = [f"y[{i}] = {name}(a[{i}]);" for i, name in enumerate(UNARY)]
    calls += [
        f"y[{len(UNARY) + i}] = {name}(a[{len(UNARY) + i}], b[{i}]);"
        for i, name in enumerate(BINARY)
    ]
    count = len(UNARY) + len(BINARY)
    source = f"""struct Kernel {{
  static constexpr int parameters = {count + len(BINARY)}, size = 0, outputs = {count};
  static void setup(const lanes::V* point, lanes::V* kept) {{ for (int i = 0; i < parameters; ++i) a()[i] = point[i]; }}
  static lanes::V* a() {{ static lanes::V x[parameters]; return x; }}
  static void step(double, const lanes::V*, lanes::V* y) {{
    using namespace lanes;
    const V* a = Kernel::a();
    const V* b = a + {count};
    {" ".join(calls)}
  }}
}};"""
    evaluate = _compiled(source, tmp_path)
    rng = np.random.default_rng(1)
    low = [v[1] for v in UNARY.values()] + [v[1][0] for v in BINARY.values()]
    low += [v[2][0] for v in BINARY.values()]
    high = [v[2] for v in UNARY.values()] + [v[1][1] for v in BINARY.values()]
    high += [v[2][1] for v in BINARY.values()]
    x = rng.uniform(low, high, size=(2000, len(low)))
    found = np.concatenate([evaluate(x[i : i + 2])[:, 0] for i in range(0, 2000, 2)])
    for i, (name, (function, *_)) in enumerate((UNARY | BINARY).items()):
        second = [x[:, count + i - len(UNARY)]] if name in BINARY else []
        np.testing.assert_allclose(
            found[:, i], function(x[:, i], *second), rtol=2e-12, atol=0.0, err_msg=name
        )


def test_special_values(tmp_path):
    """Zeros, infinities and arguments outside the domain give what numpy gives."""
    names = ["sqrt", "log", "exp", "cbrt", "atan", "acos", "abs", "sign"]
    calls = " ".join(f"y[{i}] = {n}(a);" for i, n in enumerate(names))
    source = f"""struct Kernel {{
  static constexpr int parameters = 1, size = 1, outputs = {len(names)};
  static void setup(const lanes::V* point, lanes::V* kept) {{ kept[0] = point[0]; }}
  static void step(double, const lanes::V* kept, lanes::V* y) {{
    using namespace lanes; const V a = kept[0]; {calls} }}
}};"""
    evaluate = _compiled(source, tmp_path)
    values = np.array([0.0, 1.0, -1.0, 2.0, np.nan, -3.0])
    found = np.concatenate(
        [evaluate(values[i : i + 2, None])[:, 0] for i in range(0, len(values), 2)]
    )
    functions = [
        np.sqrt,
        np.log,
        np.exp,
        np.cbrt,
        np.arctan,
        np.arccos,
        np.abs,
        np.sign,
    ]
    with np.errstate(all="ignore"):
        for i, function in enumerate(functions):
            np.testing.assert_allclose(
                found[:, i], function(values), rtol=1e-14, atol=0.0, err_msg=names[i]
            )


def test_unsupported_operation_is_refused():
    """An operation without a translation raises an error."""
    with pytest.raises(ValueError, match="Unsupported operation"):
        lane_source.source(lambda p, f: jax.scipy.special.gammaln(p) * f, 2, "Kernel")


def test_atan2_of_signed_zeros(tmp_path):
    """The result agrees with NumPy for zeros of both signs, in all quadrants and on the axes."""
    path = tmp_path / "atan2.cc"
    path.write_text("""#include "lanes.h"
extern "C" double turn(double y, double x) { return lanes::atan2(lanes::all(y), lanes::all(x))[0]; }
""")
    include = Path(lane_source.__file__).parent
    subprocess.run(
        ["c++", "-std=c++17", "-shared", "-fPIC", f"-I{include}", str(path)]
        + ["-o", str(tmp_path / "atan2.so")],
        check=True,
    )
    turn = ctypes.CDLL(str(tmp_path / "atan2.so")).turn
    turn.argtypes, turn.restype = [ctypes.c_double] * 2, ctypes.c_double
    values = [0.0, 1e-300, 1.0, 2.5, 1e300]
    values += [-x for x in values]
    y, x = (a.ravel() for a in np.meshgrid(values, values))
    found = np.array([turn(*pair) for pair in zip(y, x, strict=True)])
    expected = np.arctan2(y, x)
    np.testing.assert_allclose(found, expected, rtol=1e-15, atol=0.0)
    np.testing.assert_array_equal(np.signbit(found), np.signbit(expected))
