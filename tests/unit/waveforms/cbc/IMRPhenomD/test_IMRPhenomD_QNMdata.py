"""Tests for ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_QNMdata."""

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD_QNMdata
from ripplegw.waveforms.cbc.IMRPhenomD.IMRPhenomD_utils import _qnm_interp


def test_qnm_grid_is_bit_identical_to_jax_linspace():
    """The QNM grid keeps the exact values ``jnp.linspace`` gave with x64 enabled.

    The splined QNM tables are evaluated on this grid, so any change of rounding in
    the grid moves IMRPhenomD-family waveforms at the 1e-15 level.
    """
    grid = IMRPhenomD_QNMdata.QNMData_a
    assert isinstance(grid, np.ndarray)
    assert grid.dtype == np.float64
    np.testing.assert_array_equal(grid, np.asarray(jnp.linspace(-1, 1, 500_000)))


def test_qnm_tables_match_lal_natural_spline_near_extremal_spin():
    """Between table knots at high remnant spin the boundary condition matters.

    Reference values: LAL's ``gsl_interp_cspline`` (natural cubic spline) through the
    same table, evaluated with the GSL bundled in lalsuite 8.0.2.
    """
    spins = jnp.array([0.995, 0.9995])
    fRD_lal = np.array([0.14411447103024386, 0.1547565249300803])
    fdamp_lal = np.array([0.0034936233832405256, 0.001053718548088113])
    fRD = _qnm_interp(spins, IMRPhenomD_QNMdata.QNMData_fRD)
    fdamp = _qnm_interp(spins, IMRPhenomD_QNMdata.QNMData_fdamp)
    np.testing.assert_allclose(fRD, fRD_lal, rtol=1e-8)
    np.testing.assert_allclose(fdamp, fdamp_lal, rtol=1e-8)
