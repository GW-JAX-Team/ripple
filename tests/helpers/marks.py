"""Parametrization marks shared by the integration tests."""

import pytest

import ripplegw

# Eager calls and each extra compile on these models take seconds to minutes.
HIGHER_MODE_WAVEFORMS = {
    name
    for name in ripplegw.list_waveforms()
    if ripplegw.get_waveform_metadata(name).get("highest_mode", 2) > 2
}


def slow_for(names, slow_names):
    """``names`` as pytest parameters, with those in ``slow_names`` marked ``slow``."""
    return [
        pytest.param(name, marks=pytest.mark.slow) if name in slow_names else name
        for name in names
    ]
