"""Bindings for tabulated ringdown frequencies during coefficient generation."""

import numpy as np
import pytest

from ripplegw.waveforms.cbc import coefficient_source as source
from ripplegw.waveforms.cbc.IMRPhenomD import IMRPhenomD_utils as tables


@pytest.mark.parametrize(
    ("table", "name"),
    [(tables.QNMData_fRD, "rd"), (tables.QNMData_fdamp, "damp")],
)
def test_table_copy(table, name):
    """Tracing can materialize a distinct array with the same contents."""
    copy = np.array(table, dtype=np.float64, copy=True)
    assert source._constant(copy) == name
    for other in (copy.astype(np.float32), copy[:-1], copy[::-1]):
        with pytest.raises(ValueError, match="Unexpected aligned table"):
            source._constant(other)
    copy[0] = np.nextafter(copy[0], np.inf)
    with pytest.raises(ValueError, match="Unexpected aligned table"):
        source._constant(copy)
