"""Interpolate the precession angles of IMRPhenomXPHM in the native kernel.

The nutation is a known function of the precession phase psi.
Everything else in the angles varies slowly with the frequency, so the kernel interpolates it between a few nodes.
``slow`` returns these slow functions, and ``rebuild`` returns the angles from them.
``source`` generates the code for ``angle_panels.h``, which does the interpolation.

Here ``binary`` holds the arguments of ``_twist_modes`` from the first mass to the inclination: the two masses, the six
Cartesian spin components, the reference phase and the inclination.
``g`` is the frequency of the mode with m = 2 that has the same orbital frequency: g = 2 f / m.
"""

import jax.numpy as jnp

from ripplegw.waveforms.cbc.IMRPhenomX import IMRPhenomXPHM, lane_source
from ripplegw.waveforms.cbc.IMRPhenomX import LALSimIMRPhenomX_precession as precession
from ripplegw.waveforms.cbc.IMRPhenomX import initialize_MSA_system as msa

FUNCTIONS = 12
# Smallest square root that the rounding error of its argument allows.
ROOT_FLOOR = 1e-8


def constants(binary, f_ref):
    """Return the precession constants of a binary."""
    kept = []

    def keep(mf, setup):
        kept.append(setup)
        return (jnp.zeros((4, 1)),) * 3

    IMRPhenomXPHM._twist_modes(
        jnp.ones(1), *binary, f_ref, jnp.ones((1, 5), complex), keep
    )
    return kept[0]


def velocity(binary, g):
    """Return the orbital velocity at the frequency ``g``."""
    return jnp.cbrt(jnp.pi * (g * IMRPhenomXPHM.lal_M_sec(binary[0], binary[1])))


def cutoff(binary):
    """Return the largest ``g`` that any mode needs, with a small margin.

    It is that of the modes with m = 1.
    """
    m1, m2, _, _, chi1, _, _, chi2, *_ = binary
    eta = m1 * m2 / (m1 + m2) ** 2
    seconds = IMRPhenomXPHM.lal_M_sec(m1, m2)
    return 2.001 * precession.mf_twist_cutoff(eta, chi1, chi2, seconds) / seconds


def slow(binary, f_ref, g):
    """Return the slow functions, four values that fix the signs of two of them, the cutoff, and the size of Omegaz5.

    Args:
        binary: Arguments of ``_twist_modes`` from the first mass to the inclination.
        f_ref (float): Reference frequency in Hz.
        g: Frequency of the mode with m = 2 in Hz.

    Returns:
        Array: The ``FUNCTIONS`` slow functions and six more values that only the kernel needs.
            The last one is above 1 for a binary without usable angles.
    """
    s, v = constants(binary, f_ref), velocity(binary, g)
    orbital = s.eta / v
    total = msa.IMRPhenomX_JNorm_MSA(orbital, s.c1_over_eta, s.SAv2)
    orbital_full = msa.IMRPhenomX_L_norm_3PN_of_v(
        v,
        orbital,
        s.constants_L_0,
        s.constants_L_1,
        s.constants_L_2,
        s.constants_L_3,
        s.constants_L_4,
    )
    total_full = msa.IMRPhenomX_JNorm_MSA(orbital_full, s.c1_over_eta, s.SAv2)
    third, minus, plus = msa.IMRPhenomX_Return_Roots_MSA(
        orbital,
        total,
        s.S1_norm_2,
        s.S2_norm_2,
        s.qq,
        s.eta,
        s.delta_qq,
        s.Seff,
        s.dotS1Ln,
        s.dotS2Ln,
        s.S_0_norm,
    )
    c0, c2, c4 = msa.IMRPhenomX_Return_Constants_c_MSA(
        v,
        total,
        s.Seff,
        s.eta,
        s.eta3,
        s.inveta,
        plus,
        minus,
        s.S1_norm_2,
        s.S2_norm_2,
        s.delta_qq,
    )
    d0, d2, d4 = msa.IMRPhenomX_Return_Constants_d_MSA(
        orbital, total, jnp.sqrt(plus), plus, minus
    )
    root = jnp.sqrt(jnp.abs(d2 * d2 - 4 * d0 * d4))
    whole, part = d0 + d2 + d4, 2 * d0 + d2 + root
    nc = 2 * whole / part
    # The nutation rate without its factor 1 - v Seff, which can pass through zero. ``rebuild`` divides by it.
    rate = -msa.IMRPhenomX_Return_Psi_dot_MSA(v, 0.0, s.inveta, plus, third)
    # The amplitudes without the square roots of nc and nd, which can pass through zero.
    # The factor d0 of the first amplitude and the factor ``whole`` of the second one are cancelled by hand.
    # Each vanishes where the spin passes the axis of L, and 0 / 0 or the rounding error would remain.
    low = jnp.where(d2 > 0, 4 * d4 / (d2 + root), (d2 - root) / d0)
    amp_c = (
        c4 * part - c2 * (d2 + 2 * d4 - root) - c0 * (2 * d4 - (d2 + d4) * low)
    ) / (root * part * (1 - nc) * rate)
    # 2 d0 + d2 - root = whole (1 + h) and d2 + 2 d4 + root = whole (1 - h).
    h = (2 * (d0 + d4) - whole) / (d0 - d4 + root)
    amp_d = (
        c2 * d0 * (1 - h) - c4 * d0 * (1 + h) + c0 * (2 * d4 + (1 - h) * (d0 - whole))
    ) / (root * (d2 + root) * rate)

    def turning(square):
        """Return a value that changes sign where the spin passes the axis of L or of a spin, and one that tells which."""
        spin = jnp.sqrt(square)
        along = (total * total - orbital * orbital - square) / (2 * orbital * spin)
        first = (square + s.S1_norm_2 - s.S2_norm_2) / (2 * spin)
        side = s.Seff - along * ((1 + s.qq) * first + (1 + 1 / s.qq) * (spin - first))
        return side, jnp.sqrt(jnp.abs(1 - along**2)) - jnp.sqrt(
            jnp.abs(1 - first**2 / s.S1_norm_2)
        )

    # The elliptic function as a ratio of theta series: pi / (2 K) and the nome.
    nutates = jnp.abs(minus - plus) > 1e-5
    k = jnp.sqrt(jnp.sqrt(1 - jnp.clip((minus - plus) / (third - plus), 0, 1)))
    a = 0.5 * (1 - k) / (1 + k)
    a4 = a**4
    nome = a * (1 + a4 * (2 + a4 * (15 + a4 * (150 + a4 * 1707))))
    n2 = nome * nome
    n4 = n2 * n2
    theta = 1 + 2 * nome + 2 * n4 + 2 * n4 * n4 * nome
    ratio = theta / (1 + n2 + n4 * n2)

    offset, step = (
        0.5 * (total / orbital + orbital / total - plus / (total * orbital)),
        (plus - minus) / (total * orbital) * d0,
    )
    half = 0.5 / (orbital_full * total_full)
    phiz = msa.IMRPhenomX_Return_phiz_MSA(
        v, total, s.eta, s.inveta, s.eta2, s.eta4, s.c1, s.SAv, s.SAv2, s.invSAv, s.invSAv2,
        s.Omegaz0_coeff, s.Omegaz1_coeff, s.Omegaz2_coeff, s.Omegaz3_coeff, s.Omegaz4_coeff, s.Omegaz5_coeff, s.phiz_0,
    )  # fmt: skip
    zeta = msa.IMRPhenomX_Return_zeta_MSA(
        v, s.eta, s.Omegazeta0_coeff, s.Omegazeta1_coeff, s.Omegazeta2_coeff, s.Omegazeta3_coeff,
        s.Omegazeta4_coeff, s.Omegazeta5_coeff, s.zeta_0,
    )  # fmt: skip

    def where(x, other=0.0):
        return jnp.where(nutates, x, other)

    return jnp.stack(
        [
            phiz,
            zeta,
            where(amp_c),
            where(amp_d),
            where(offset + step / (root - d2)),
            where(offset - step / (root + d2)),
            where(jnp.sqrt(jnp.abs(nc)), 1.0),
            where(jnp.sqrt(jnp.abs(2 * d0 / part)), 1.0),
            1 / theta**2,
            half * (total_full**2 + orbital_full**2 - plus),
            where(half * (plus - minus)) * ratio**2,
            nome,
            *turning(minus),
            *turning(plus),
            cutoff(binary),
            jnp.abs(s.Omegaz5) / precession.LARGEST_OMEGAZ5,
        ]
    )


def rebuild(binary, f_ref, g, q):
    """Return alpha, epsilon and cos(beta) from the slow functions.

    Args:
        binary: Arguments of ``_twist_modes`` from the first mass to the inclination.
        f_ref (float): Reference frequency in Hz.
        g: Frequency of the mode with m = 2 in Hz.
        q: The first ``FUNCTIONS`` values of ``slow``.

    Returns:
        tuple: The angles alpha and epsilon, and the cosine of beta.
    """
    s, v = constants(binary, f_ref), velocity(binary, g)
    phiz, zeta, amp_c, amp_d, along_c, along_d, rc, rd, turn, middle, swing, nome = q
    # A root and its amplitude vanish together. Below the floor both are only rounding error.
    rc, rd = jnp.maximum(jnp.abs(rc), ROOT_FLOOR), jnp.maximum(jnp.abs(rd), ROOT_FLOOR)
    slowing = 1 / (1 - v * s.Seff)
    psi = msa.IMRPhenomX_psiofv(v, v * v, s.psi0, s.psi1, s.psi2, s.g0, s.delta_qq)
    sine, cosine = jnp.sin(2 * psi), jnp.cos(2 * psi)
    # arctan(t) - arctan(r t) = arctan((1 - r) sin(2 psi) / (1 + r + (1 - r) cos(2 psi))) with t = tan(psi).
    amp_c = (
        slowing
        * jnp.abs(amp_c)
        / rc
        * jnp.arctan((1 - rc) * sine / (1 + rc + (1 - rc) * cosine))
    )
    amp_d = (
        slowing
        * jnp.abs(amp_d)
        / rd
        * jnp.arctan((1 - rd) * sine / (1 + rd - (1 - rd) * cosine))
    )
    c = jnp.cos(2 * turn * psi)
    c2, c3 = 2 * c * c - 1, c * (4 * c * c - 3)
    n2 = nome * nome
    n4 = n2 * n2
    top = 1 - n2 * (1 + 2 * c) + n4 * n2 * (1 + 2 * c + 2 * c2)
    low = 1 - 2 * nome * c + 2 * n4 * c2 - 2 * n4 * n4 * nome * c3
    ratio = top / low
    beta = jnp.clip(middle + swing * (0.5 - 0.5 * c) * (ratio * ratio), -1, 1)
    return (
        phiz + amp_c + amp_d - s.alpha_offset,
        zeta + amp_c * along_c + amp_d * along_d - s.epsilon_offset,
        beta,
    )


def source(function, binary, size, f_ref):
    """Generate the code of a function of the waveform, with interpolated precession angles.

    Args:
        function: Function of a vector of parameters, one frequency and ``angles``, which it passes to
            ``_twist_modes`` as ``precession_angles``. It returns a tuple of arrays of real numbers.
        binary: Function of the vector of parameters that returns the arguments of ``_twist_modes`` from the
            first mass to the inclination.
        size (int): Number of parameters.
        f_ref (float): Reference frequency in Hz.

    Returns:
        str: The structures ``Slow``, ``Rebuild`` and ``Full``, for ``panels::Wave`` of ``angle_panels.h``.
    """

    def full(p, f, q):
        q = q.reshape(4, FUNCTIONS)

        def angles(mf, setup):
            rows = [
                rebuild(binary(p), f_ref, 2 * f / m, q[m - 1]) for m in (1, 2, 3, 4)
            ]
            return tuple(jnp.stack(x)[:, None] for x in zip(*rows, strict=True))

        return function(p, f, angles)

    def nodes(p, g):
        return (slow(binary(p), f_ref, g),)

    def rebuilt(p, g, q):
        return (jnp.stack(rebuild(binary(p), f_ref, g, q)),)

    return "\n".join(
        (
            lane_source.source(nodes, size, "Slow"),
            lane_source.source(rebuilt, size, "Rebuild", FUNCTIONS),
            lane_source.source(full, size, "Full", 4 * FUNCTIONS),
        )
    )
