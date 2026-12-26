# Uses ripple routines adapted from LALSuite, modified 2026-12-20. See NOTICE.md and LICENSE.

"""Aligned PhenomD modes for dense or sparse frequency evaluation."""

import math

import jax
import jax.numpy as jnp

from ripplegw.constants import MTSUN, PI
from ripplegw.conversions import Mc_eta_to_ms
from ripplegw.waveforms.cbc.IMRPhenom_NRTidal import IMRPhenomD_NRTidalv2 as tidal
from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD as d
from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD_utils as tables


def aligned_parts(f, params, f_ref, *, delta_f=None, backend="shared"):
    """Return signed amplitude and phase in radians for h = A exp(i phase).

    Use float64 and ripple's gen_IMRPhenomD parameter order. For NRTidalv2
    insert component lambda1, lambda2 before distance. Frequencies are
    positive Hz. Supply the original positive grid spacing as a static
    delta_f for sparse evaluation. Without it a dense grid is assumed.
    The reference backend uses the original dense routines and infers
    spacing from the first two bins. No inclination factors are applied.
    """
    return _evaluate(f, params, f_ref, delta_f, backend, phase_only=False)


def aligned_phase(f, params, f_ref, *, delta_f=None):
    """Return the shared aligned phase in radians without evaluating amplitude.

    Parameters and the frequency spacing convention match aligned_parts.
    The returned phase includes the reference, coalescence time, orbital
    phase, cutoff convention and, for nine parameters, tidal corrections.
    """
    return _evaluate(f, params, f_ref, delta_f, "shared", phase_only=True)[1]


def _inspiral_search_parts(f, params, f_ref):
    """Evaluate the low-mass PhenomD search template, with full amplitude."""
    if params.shape != (7,) or jnp.ndim(f_ref) != 0:
        raise ValueError("Expected seven search parameters and a scalar reference")
    return _evaluate(f, params, f_ref, None, "shared", phase_only=False, inspiral=True)


def _fit_parts(dense, edges, params, f_ref, *, share):
    """Return dense amplitude and separately spaced sparse phase for a BBH fit.

    Each invocation owns its intermediates. Never infer sparse phase from
    selected dense bins because the two grids can have different cutoffs.
    """
    if (
        type(share) is not bool
        or params.shape != (7,)
        or jnp.ndim(f_ref) != 0
        or dense.ndim != 1
        or dense.size < 2
        or edges.ndim != 1
        or edges.size < 2
        or edges.dtype != jnp.float64
    ):
        raise ValueError("Invalid aligned fit inputs")
    return _evaluate(
        dense, params, f_ref, None, "shared", phase_only=False, fit=(edges, share)
    )


def _evaluate(
    f, params, f_ref, delta_f, backend, *, phase_only, inspiral=False, fit=None
):
    if not jax.config.x64_enabled or any(
        table.dtype != jnp.float64
        for table in (
            tables.PhenomD_coeff_table,
            tables.QNMData_fRD,
            tables.QNMData_fdamp,
        )
    ):
        raise RuntimeError("Set JAX_ENABLE_X64=1 before importing ripplegw")
    if f.ndim != 1 or not f.size or params.shape not in ((7,), (9,)):
        raise ValueError("Expected frequencies and seven or nine aligned parameters")
    if f.dtype != jnp.float64 or params.dtype != jnp.float64:
        raise TypeError("Use float64 frequencies and parameters")
    if delta_f is None:
        if f.size < 2:
            raise ValueError("A single frequency needs delta_f")
        df = f[1] - f[0]
    elif not math.isfinite(delta_f) or delta_f <= 0:
        raise ValueError("Expected positive finite delta_f")
    else:
        df = delta_f
    m1, m2 = Mc_eta_to_ms(params[:2])
    theta = jnp.array([m1, m2, *params[2:-3]])
    ext = params[-3:]
    binary = theta[:4]
    tides = params.size == 9
    if backend == "reference":
        if delta_f is not None:
            raise ValueError("Reference requires a dense grid without delta_f")
        if tides:
            amp, psi = tidal.bbh_amp_psi(f, theta, ext, f_ref)
            return tidal.amplitude_of(f, theta, ext, amp), tidal.phase_of(f, theta, psi)
        coeff = d.get_coeffs(binary)
        return d.amplitude_of(f, binary, ext, coeff), d.phase_of(
            f, binary, ext, coeff, f_ref
        )
    if backend != "shared":
        raise ValueError("Unknown aligned backend")

    coeff = d.get_coeffs(binary)
    joins = d.get_transition_frequencies(binary, coeff[5], coeff[6])
    amp = None
    if fit is not None:
        # Keep the original amplitude arithmetic and dense spacing. Only
        # the phase evaluation below needs the sparse spacing.
        edges, share = fit
        amp = d.Amp(f, binary, coeff, joins, D=ext[0], delta_f=df)
        if not share:
            return amp, aligned_phase(edges, params, f_ref)
        f = edges
        df = edges[1] - edges[0]
    mass = (m1 + m2) * MTSUN
    slope = jax.grad(d.get_IIb_raw_phase)(joins[3] * mass, binary, coeff, *joins[4:])
    # Evaluate the anchor in the same pass to reuse phase matching coefficients.
    grid = jnp.append(f, f_ref)
    if inspiral:
        # Match Phase's separate mass conversions, including their rounding.
        raw = d.get_inspiral_phase(grid * (m1 * MTSUN + m2 * MTSUN), binary, coeff)
    elif tides:
        raw = tidal.Phase_with_qm_correction(grid, binary, theta, coeff, joins)
    else:
        raw = d.Phase(grid, binary, coeff, joins)
    psi = raw[:-1] - (slope * (f * mass - f_ref * mass) + raw[-1])
    psi += 2 * PI * f * ext[1] - 2 * ext[2]
    cutoff = jnp.floor(d.fM_CUT / mass / df) * df
    psi = jnp.where(f < cutoff, psi, 2 * PI)
    if inspiral:
        # Poison the entire row after applying the cutoff. The checked search
        # rejects any nonfinite score, even if this template would lose.
        limits = jnp.asarray(joins[:2])
        valid = (
            jnp.isfinite(mass)
            & (mass > 0)
            & jnp.all(jnp.isfinite(limits))
            & jnp.all(grid > 0)
            & (jnp.max(grid) < jnp.min(limits))
        )
        psi = jnp.where(valid, psi, jnp.nan)
    if fit is None and not phase_only:
        amp = d.Amp(f, binary, coeff, joins, D=ext[0], delta_f=df)
    if tides:
        x = (PI * mass * f) ** (2 / 3)
        kappa = tidal.get_kappa(theta)
        psi += tidal.get_tidal_phase(x, theta, kappa) + tidal.get_spin_phase_correction(
            x, theta
        )
        if amp is not None:
            merger = tidal.get_merger_frequency(theta, kappa)
            amp += tidal.get_tidal_amplitude(x, theta, kappa, distance=ext[0])
            amp *= tidal.get_planck_taper(f, merger)
    return amp, -psi


def relative_strain(candidate, fiducial, *, mixed=False):
    """Return complex mode ratio and usable mask. Fall back to dense on invalid bins.

    Divide and difference in double precision before optional fp32 phasor
    arithmetic. Invalid bins carry a zero placeholder, never a measured ratio.
    """
    a, p = candidate
    b, q = fiducial
    if not a.size or a.ndim != 1 or any(x.shape != a.shape for x in (p, b, q)):
        raise ValueError("Expected matching nonempty vectors")
    if any(x.dtype != jnp.float64 for x in (a, p, b, q)):
        raise TypeError("Use float64 amplitude and phase")
    valid = b != 0
    dtype = jnp.float32 if mixed else jnp.float64
    scale = (a / jnp.where(valid, b, 1.0)).astype(dtype)
    angle = p - q
    if mixed:
        # Keep the low phase bits even when the candidate is many cycles away.
        angle = (angle - (2 * PI) * jnp.rint(angle / (2 * PI))).astype(dtype)
    z = scale * jnp.exp(1j * angle)
    valid &= jnp.isfinite(z) & jnp.isfinite(b) & ((a == 0) | (scale != 0))
    return jnp.where(valid, z, 0), valid
