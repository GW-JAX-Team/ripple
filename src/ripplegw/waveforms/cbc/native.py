# Uses ripple routines adapted from LALSuite, modified 2026-12-20. See NOTICE.md and LICENSE.
"""Optional fp64 PhenomD and NRTidalv2 frequency evaluation via XLA FFI."""

import ctypes
import math
import os

import jax
import jax.numpy as jnp

from ripplegw.constants import MPC, MTSUN, PI, C
from ripplegw.conversions import Mc_eta_to_ms
from ripplegw.waveforms.cbc import aligned
from ripplegw.waveforms.cbc.IMRPhenom_NRTidal import IMRPhenomD_NRTidalv2 as tidal
from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD as d

_LIBRARIES = {}


def registered_library(target):
    """Return the loaded library for a registered target, or None."""
    return _LIBRARIES.get(target)


def coefficient_target(kernel):
    """Name of the companion coefficient handler for a waveform target."""
    return kernel.replace("ripple_aligned_", "ripple_coefficients_", 1)


def register(path, backend):
    """Register a library built with the aligned waveform handler."""
    if backend not in ("cpu", "cuda"):
        raise ValueError("Expected cpu or cuda")
    lib = ctypes.CDLL(os.fspath(path))
    name = f"ripple_aligned_{backend}_{id(lib)}"
    jax.ffi.register_ffi_target(
        name,
        jax.ffi.pycapsule(lib.ripple_aligned),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    jax.ffi.register_ffi_target(
        coefficient_target(name),
        jax.ffi.pycapsule(lib.ripple_coefficients),
        platform="CUDA" if backend == "cuda" else "cpu",
    )
    _LIBRARIES[name] = lib
    return name


def _setup(params):
    m1, m2 = Mc_eta_to_ms(params[:2])
    theta = jnp.array([m1, m2, *params[2:-3]])
    coeff = d.get_coeffs(theta[:4])
    joins = d.get_transition_frequencies(theta[:4], coeff[5], coeff[6])
    return theta, coeff, joins


def boundaries(params, delta_f):
    """Return ripple's four joins, ringdown frequencies, amplitude cutoff and tidal taper start."""
    theta, _, joins = _setup(params)
    mass = theta[0] * MTSUN + theta[1] * MTSUN
    merger = (
        tidal.get_merger_frequency(theta, tidal.get_kappa(theta))
        if params.size == 9
        else None
    )
    return joins, jnp.floor(d.fM_CUT / mass / delta_f) * delta_f, merger


def _pack(params, f_ref, df):
    """Compute frequency-independent terms once per walker. Layout matches aligned_native.h."""
    theta, c, j = _setup(params)
    binary = theta[:4]
    m1, m2 = theta[:2]
    mass = m1 * MTSUN + m2 * MTSUN
    total = (m1 + m2) * MTSUN
    distance, time, phase = params[-3:]
    tides = params.size == 9
    eta, *pn = d.phase_coefficients(binary)
    amp = d.amp_coefficients(binary, c)
    middle = d.intermediate_coefficients(binary, c, *j[2:])

    def inspiral(x):
        base = d.get_inspiral_phase(x, binary, c)
        return base + tidal.get_qm_phase_correction(x, theta) if tides else base

    offsets = d.phase_offsets(inspiral, binary, c, j, total if tides else mass)
    slope = jax.grad(d.get_IIb_raw_phase)(j[3] * total, binary, c, *j[4:])
    anchor = (
        tidal.Phase_with_qm_correction(f_ref, binary, theta, c, j)
        if tides
        else d.Phase(f_ref, binary, c, j)
    )
    scale = (
        d.get_Amp0(jnp.asarray(1.0), eta)
        * 2
        * jnp.sqrt(5 / (64 * PI))
        * mass**2
        / (distance * MPC / C)
    )
    # The dense implementation uses distinct addition orders for the two cutoffs.
    values = [
        *c,
        *j,
        *pn,
        *amp,
        *middle,
        *offsets,
        mass,
        eta,
        jnp.floor(d.fM_CUT / mass / df) * df,
        scale,
        f_ref,
        anchor,
        slope,
        time,
        phase,
        total,
        jnp.floor(d.fM_CUT / total / df) * df,
    ]
    if tides:
        _, qm4, qm6 = tidal.qm_coefficients(theta)
        kappa = tidal.get_kappa(theta)
        merger = tidal.get_merger_frequency(theta, kappa)
        spin = tidal.get_spin_phase_correction(jnp.asarray(1.0), theta)
        amp0 = (
            -9
            * kappa
            * tidal.get_amp0_lal(m1 + m2, distance * MPC)
            * 2
            * jnp.sqrt(PI / 5)
        )
        newton, *rational = tidal.TIDAL_PHASE
        phase0 = -kappa * newton / ((m1 * MTSUN / mass) * (m2 * MTSUN / mass))
        values.extend(
            [qm4, qm6, merger, spin, amp0, phase0, *tidal.TIDAL_AMPLITUDE, *rational]
        )
    if len(values) != (81 if tides else 64):
        raise ValueError("Unexpected aligned coefficient layout")
    return jnp.asarray(values)


def frequency_powers(grid):
    """Pack a positive frequency vector for factored CUDA walks, one row per power."""
    import numpy as np

    f = np.asarray(grid, dtype=np.float64)
    if (
        f.ndim != 1
        or len(f) < 2
        or not np.all(np.isfinite(f) & (f > 0))
        or not np.all(np.diff(f) > 0)
    ):
        raise ValueError("Expected increasing positive frequencies")
    root = np.cbrt(f)
    # Row order is shared with the factored branch of aligned_native.h.
    powers = np.stack(
        (
            f,
            root,
            1 / root,
            np.log(f),
            f ** (-7 / 6),
            f**0.75,
            1 / f,
            f * f * np.sqrt(root),
            f ** (2 * 2.89 / 3),
        )
    )
    if not np.all(np.isfinite(powers)):
        raise ValueError("Nonfinite frequency power")
    return powers


def coefficient_source(*, factored=False):
    """Generate CPU and CUDA coefficient routines for the current ripple installation."""
    from ripplegw.waveforms.cbc import coefficient_source

    return coefficient_source.source(_pack, factored=factored)


def fast_table_source():
    """Emit ripple's PhenomD coefficient table in float32 for fast CUDA and SIMD walks."""
    import numpy as np

    table = np.asarray(aligned.tables.PhenomD_coeff_table, dtype=np.float32)
    if table.shape != (19, 11) or not np.all(np.isfinite(table)):
        raise ValueError("Unexpected PhenomD coefficient table")
    rows = [
        "  {" + ", ".join(f"{float(v).hex()}f" for v in row) + "}," for row in table
    ]
    return "\n".join(["RF_CONST float kPhenomDCoeffsF32[19][11] = {", *rows, "};"])


def _coefficients(p, ref, df, kernel):
    shape = jax.ShapeDtypeStruct((64 if p.size == 7 else 81,), jnp.float64)
    call = jax.ffi.ffi_call(
        coefficient_target(kernel), shape, vmap_method="expand_dims"
    )
    return call(
        jnp.append(p, jnp.array([ref, df])),
        aligned.tables.QNMData_fRD,
        aligned.tables.QNMData_fdamp,
    )


def aligned_parts(f, params, f_ref, *, delta_f, kernel):
    """Return signed amplitude and phase on a shared grid, with portable JAX derivatives."""
    if not isinstance(kernel, str) or kernel not in _LIBRARIES:
        raise ValueError("Expected a registered ripple waveform kernel")
    if f.ndim != 1 or not f.size or params.shape not in ((7,), (9,)):
        raise ValueError("Expected nonempty grid and seven or nine aligned parameters")
    if not math.isfinite(delta_f) or delta_f <= 0:
        raise ValueError("Expected positive finite delta_f")
    if f.dtype != jnp.float64 or params.dtype != jnp.float64:
        raise TypeError("Expected fp64 frequencies and parameters")
    if (
        not jax.config.x64_enabled
        or aligned.tables.PhenomD_coeff_table.dtype != jnp.float64
    ):
        raise RuntimeError("Enable double precision before importing ripple")
    shape = jax.ShapeDtypeStruct(f.shape, jnp.float64)
    call = jax.ffi.ffi_call(kernel, (shape, shape), vmap_method="expand_dims")

    @jax.custom_jvp
    def evaluate(grid, p, ref):
        return tuple(call(grid, _coefficients(p, ref, delta_f, kernel)))

    @evaluate.defjvp
    def derivative(primals, tangents):
        def control(grid, p, ref):
            return aligned.aligned_parts(grid, p, ref, delta_f=delta_f)

        return evaluate(*primals), jax.jvp(control, primals, tangents)[1]

    return evaluate(f, params, jnp.asarray(f_ref, dtype=jnp.float64))
