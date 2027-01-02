"""Tests of the interpolated precession angles of the native IMRPhenomXPHM kernel."""

import ctypes
import shutil
import subprocess
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from ripplegw.conversions import Mc_eta_to_ms
from ripplegw.waveforms.cbc.IMRPhenomX import (
    LALSimIMRPhenomX_precession as precession,
)
from ripplegw.waveforms.cbc.IMRPhenomX import slow_angles
from ripplegw.waveforms.cbc.IMRPhenomX.IMRPhenomXPHM import (
    _twist_modes,
    msa_angles_fail,
)

F_REF = 20.0
# A binary for which LAL has no MSA angles: the chirp mass, the symmetric mass ratio, the spins and the inclination.
REFUSED = [
    17.48385098872788,
    0.17497299446581446,
    0.06040637387592876,
    -0.060971215699233874,
    -0.07046989952558672,
]
REFUSED += [
    0.15231131565577988,
    0.6823636876645965,
    -0.32584551531075856,
    1.5228668317158163,
]
FREQUENCIES = np.geomspace(20.0, 900.0, 40)
# Component masses, spins and inclination.
POINTS = np.array(
    [
        [36.0, 29.0, 0.3, -0.2, 0.4, 0.1, 0.5, -0.3, 2.6],
        [60.0, 12.0, 0.6, 0.3, -0.5, -0.2, 0.1, 0.7, 0.4],
        [20.0, 19.0, -0.1, 0.7, 0.1, 0.4, -0.4, 0.2, 1.5],
        [45.0, 8.0, 0.02, 0.85, 0.3, 0.3, 0.3, -0.6, 1.1],
        # The factor 1 - v S_eff of the nutation rate becomes negative.
        [36.0, 29.0, 0.1, 0.05, 0.97, -0.08, 0.1, 0.96, 0.8],
    ]
)
CALL = """
extern "C" int evaluate(const double* point, const double* f, int count, double* out, int* refused) {
  using namespace lanes;
  V x[Full::parameters], y[Full::outputs];
  for (int i = 0; i < Full::parameters; ++i)
    for (int k = 0; k < width; ++k) x[i][k] = point[(k % 2) * Full::parameters + i];
  const panels::Grid grid(f, count);
  const panels::Wave<Full, Slow, Rebuild> wave(x, grid);
  for (int n = 0; n < count; ++n) {
    wave.step(n, y);
    for (int k = 0; k < 2; ++k)
      for (int i = 0; i < Full::outputs; ++i) out[(k * count + n) * Full::outputs + i] = y[i][k];
  }
  int exact = 0;
  for (int slot : wave.slot) exact += slot < 0;
  for (int k = 0; k < 2; ++k) refused[k] = wave.refused[k] != 0;
  return exact;
}
"""


def binary(p):
    """Return the masses, the spins, the reference phase and the inclination."""
    return (*(p[i] for i in range(8)), 0.0, p[8])


def refused_point():
    """Return the binary without MSA angles in the layout of ``POINTS``."""
    m1, m2 = Mc_eta_to_ms(jnp.array(REFUSED[:2]))
    return np.array([m1, m2, *REFUSED[2:]])


def twist(p, f, *angles):
    """Return the plus and cross factors of modes of unit size, and the polarisation angle."""
    seconds = precession.lal_mass_conventions(p[0], p[1])[-1] * precession.MTSUN
    ones = jnp.ones((5, 1), dtype=complex)
    plus, cross, zeta = _twist_modes(
        f[None] * seconds, *binary(p), F_REF, ones, *angles
    )
    parts = [*plus[0].real, *plus[0].imag, *cross[0].real, *cross[0].imag, zeta]
    return (jnp.stack(parts),)


def compare(p, g):
    """Return the rebuilt angles, those of ripple for m = 1, the factor that changes its sign, and wrong angles."""
    setup = slow_angles.constants(binary(p), F_REF)
    q = slow_angles.slow(binary(p), F_REF, g)[: slow_angles.FUNCTIONS]
    seconds = precession.lal_mass_conventions(p[0], p[1])[-1] * precession.MTSUN
    mf = g * seconds / 2
    return (
        jnp.stack(slow_angles.rebuild(binary(p), F_REF, g, q)),
        jnp.stack(precession.compute_evolved_spin_given_setup(mf, 1, setup)),
        1 - slow_angles.velocity(binary(p), g) * setup.Seff,
        jnp.stack(slow_angles.rebuild(binary(p), F_REF, g, q.at[2].multiply(1.01))),
    )


def test_rebuilt_angles_match_ripple():
    """Without interpolation the angles are those of ripple, also where the nutation rate changes its sign."""
    part = np.linspace(0.0, 0.999, 60)
    top = np.asarray(jax.vmap(lambda p: slow_angles.cutoff(binary(p)))(POINTS))
    g = F_REF + part * (top[:, None] - F_REF)
    over_g = jax.vmap(compare, in_axes=(None, 0))
    found, expected, factor, wrong = map(
        np.asarray, jax.jit(jax.vmap(over_g))(POINTS, g)
    )
    assert (factor[-1] < 0).any() and (factor[:-1] > 0).all()
    assert np.abs(found - expected).max() < 1e-8
    assert np.abs(wrong - expected).max() > 1e-5


def test_angles_where_the_spin_passes_the_orbital_axis():
    """The angles stay finite and smooth at a frequency where a common factor of their terms vanishes."""
    m1, m2 = Mc_eta_to_ms(jnp.array([29.870673318861172, 0.24739791442804307]))
    spins = [-0.38734922280922024, -0.27209160843992725, -0.06164263326368825]
    spins += [0.6367782873725617, -0.5178070140224461, -0.1769580630947873]
    p = jnp.array([m1, m2, *spins, 2.7349487753118695])
    g = 57.0 * (1 + np.linspace(-1e-8, 1e-8, 4001))

    def both(g):
        q = slow_angles.slow(binary(p), F_REF, g)[: slow_angles.FUNCTIONS]
        return q, jnp.stack(slow_angles.rebuild(binary(p), F_REF, g, q))

    values, angles = map(np.asarray, jax.jit(jax.vmap(both))(g))
    assert np.isfinite(values).all() and np.isfinite(angles).all()
    # The second amplitude does not change over such a narrow range.
    np.testing.assert_allclose(values[:, 3], values[0, 3], rtol=1e-6)


def test_binaries_without_angles():
    """Only the binary that LAL refuses fails the test, also next to it."""
    fail = jax.jit(jax.vmap(lambda p: msa_angles_fail(*p[:8], F_REF)))
    assert not np.asarray(fail(POINTS)).any()
    near = refused_point() * (1 + 1e-6 * np.linspace(-1, 1, 9)[:, None])
    assert np.asarray(fail(near)).all()


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a compiler")
def test_interpolated_kernel_matches_ripple(tmp_path):
    """The kernel agrees with the portable twist, and a changed term does not pass."""
    source = slow_angles.source(twist, binary, POINTS.shape[1], F_REF)
    over_f = jax.vmap(lambda p, f: twist(p, f)[0], in_axes=(None, 0))
    expected = np.asarray(
        jax.jit(jax.vmap(over_f, in_axes=(0, None)))(POINTS, FREQUENCIES)
    )

    points = np.concatenate([POINTS, refused_point()[None]])

    def evaluate(text, name):
        path = tmp_path / f"{name}.cc"
        path.write_text(
            f'#include "lanes.h"\nnamespace {{\n{text}\n}}\n#include "angle_panels.h"\n{CALL}'
        )
        include = Path(slow_angles.__file__).parent
        command = ["c++", "-std=c++17", "-O0", "-shared", "-fPIC", f"-I{include}"]
        subprocess.run([*command, str(path), "-o", str(path) + ".so"], check=True)
        library = ctypes.CDLL(str(path) + ".so")
        found, exact, refused = [], [], []
        for pair in ([0, 1], [2, 3], [4, 4], [4, 5]):
            out = np.empty((2, *expected.shape[1:]))
            x, flags = np.ascontiguousarray(points[pair]), np.empty(2, np.int32)
            exact.append(
                library.evaluate(
                    x.ctypes.data_as(ctypes.c_void_p),
                    FREQUENCIES.ctypes.data_as(ctypes.c_void_p),
                    len(FREQUENCIES),
                    out.ctypes.data_as(ctypes.c_void_p),
                    flags.ctypes.data_as(ctypes.c_void_p),
                )
            )
            found.append(out)
            refused += list(flags)
        return np.concatenate(found), exact, refused

    found, exact, refused = evaluate(source, "right")
    # Exact values everywhere would pass without any interpolation.
    assert min(exact) == 0
    # The point without angles does not change the panels of the point next to it.
    assert exact[3] == exact[2]
    assert refused == [0] * 7 + [1]
    expected = expected[[0, 1, 2, 3, 4, 4, 4]]
    assert np.abs(found[:7] - expected).max() < 1e-4
    # The first slow function, in the structure Slow that comes first.
    changed = source.replace("out[0] = ", "out[0] = 1.01 * ", 1)
    assert np.abs(evaluate(changed, "wrong")[0][:7] - expected).max() > 1e-2


@pytest.mark.skipif(shutil.which("c++") is None, reason="needs a compiler")
def test_weights_at_a_node(tmp_path):
    """A frequency on a node takes the value of this node, and the weights next to it are close."""
    path = tmp_path / "weights.cc"
    path.write_text("""#include "angle_panels.h"
extern "C" void weights(double x, const double* at, double* out) { panels::Grid::weights(x, at, out); }
""")
    include = Path(slow_angles.__file__).parent
    subprocess.run(
        ["c++", "-std=c++17", "-shared", "-fPIC", f"-I{include}", str(path)]
        + ["-o", str(tmp_path / "weights.so")],
        check=True,
    )
    library = ctypes.CDLL(str(tmp_path / "weights.so"))
    nodes = 3 + 0.2 * np.cos(np.pi * (np.arange(6) + 0.5) / 6)

    def weights(x):
        out = np.empty(6)
        library.weights(
            ctypes.c_double(x),
            nodes.ctypes.data_as(ctypes.c_void_p),
            out.ctypes.data_as(ctypes.c_void_p),
        )
        return out

    for k, node in enumerate(nodes):
        np.testing.assert_array_equal(weights(node), np.eye(6)[k])
        near = weights(np.nextafter(node, 4))
        np.testing.assert_allclose(near, np.eye(6)[k], rtol=0.0, atol=1e-13)
