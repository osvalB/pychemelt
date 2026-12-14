"""Subsampling must stop when a stride cannot reduce the data any further."""

import numpy as np
import pytest

from pychemelt import Monomer
from pychemelt.utils.processing import subset_data


class GuardedArray(np.ndarray):
    """Turn a repeated non-shrinking stride into a test failure instead of a hang."""

    def __getitem__(self, key):
        if key == slice(None, None, 2) and len(self) <= 1:
            pytest.fail("Repeated stride on a trace that cannot shrink")
        return super().__getitem__(key)


@pytest.mark.parametrize("length", [0, 1, 2, 11])
def test_one_point_limit(length):
    data = np.arange(length)
    result = subset_data(data.view(GuardedArray), 1)
    np.testing.assert_array_equal(np.asarray(result), data[:1])


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_limit(limit):
    with pytest.raises(ValueError, match="max_points"):
        subset_data(np.arange(5).view(GuardedArray), limit)


def test_matching_temperature_and_signal_indices():
    sample = Monomer()
    sample.temp_lst_multiple = [[np.arange(20, 28).view(GuardedArray)]]
    sample.signal_lst_multiple = [[np.arange(40, 48).view(GuardedArray)]]
    sample.max_points = 1
    sample.expand_multiple_signal()
    np.testing.assert_array_equal(sample.temp_lst_expanded[0], [20])
    np.testing.assert_array_equal(sample.signal_lst_expanded[0], [40])


def test_existing_stride_at_threshold_is_preserved():
    data = np.arange(200)
    np.testing.assert_array_equal(subset_data(data, 100), data[::4])
