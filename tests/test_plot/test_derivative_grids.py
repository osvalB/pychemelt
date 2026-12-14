"""Experimental and predicted derivatives can use different temperature grids."""

import numpy as np
import pytest

from pychemelt import Monomer, plot_unfolding
from pychemelt.utils.math import first_derivative_savgol


def sample_with_uneven_temperatures():
    sample = Monomer()
    for i, name in enumerate(["A", "B"]):
        first = np.linspace(20 + i, 90 + i, 142)
        second = np.linspace(21 + i, 89 + i, 145)
        first[2] += 0.02
        second[1] += 0.02
        sample.temp_dic[name] = [first, second]
        sample.signal_dic[name] = [np.tanh((t - 55) / 4) for t in [first, second]]
    sample.set_signal(["A", "B"])
    sample.set_denaturant_concentrations([1., 2.])
    sample.select_conditions(normalise_to_global_max=False)
    return sample


def test_derivative_markers_use_interpolated_temperature_grid():
    sample = sample_with_uneven_temperatures()
    fig = plot_unfolding(sample, plot_derivative=True)
    traces = [trace for trace in fig.data if trace.x[0] is not None]
    assert len(traces) == 4
    for index, trace in enumerate(traces):
        i, j = divmod(index, 2)
        t = sample.temp_lst_multiple[i][j]
        expected = np.arange(t.min(), t.max(), 0.1)
        np.testing.assert_array_equal(trace.x, expected)
        np.testing.assert_array_equal(trace.y, sample.deriv_lst_multiple[i][j])
        assert len(trace.y) == len(expected)


@pytest.mark.parametrize("max_points", [None, 100])
def test_fitted_derivatives_keep_separate_prediction_grids(max_points):
    sample = sample_with_uneven_temperatures()
    sample.max_points = max_points
    sample.expand_multiple_signal()
    sample.global_fit_params = [55.]
    sample.predicted_lst_multiple = [
        [2 * y for y in sample.signal_lst_expanded[i:i + 2]] for i in [0, 2]
    ]

    fig = plot_unfolding(sample, plot_derivative=True)
    traces = [trace for trace in fig.data if trace.x[0] is not None]
    assert len(traces) == 8
    for index, t in enumerate(sample.temp_lst_expanded):
        i, j = divmod(index, 2)
        observed, fitted = traces[2 * index:2 * index + 2]
        stride = 8 if max_points else 1
        np.testing.assert_array_equal(observed.x, sample.temp_deriv_lst_multiple[i][j][::stride])
        np.testing.assert_array_equal(observed.y, sample.deriv_lst_multiple[i][j][::stride])

        # Subsetting removes the uneven reading on the second trace only.
        y = sample.predicted_lst_multiple[i][j]
        if max_points and j == 1:
            grid = t
        else:
            grid = np.arange(t.min(), t.max(), 0.1)
            y = np.interp(grid, t, y)
        np.testing.assert_array_equal(fitted.x, grid)
        np.testing.assert_allclose(fitted.y, first_derivative_savgol(grid, y, 8))


def test_derivative_grids_survive_json_round_trip(tmp_path):
    sample = sample_with_uneven_temperatures()
    sample.expand_multiple_signal()
    sample.global_fit_params = [55.]
    sample.predicted_lst_multiple = sample.signal_lst_multiple
    expected = plot_unfolding(sample, plot_derivative=True)

    path = tmp_path / "sample.json"
    sample.save_state_as_json(path)
    restored = Monomer()
    restored.load_state_from_json(path)
    for legacy in [False, True]:
        if legacy:
            del restored.predicted_temp_deriv_lst_multiple
        actual = plot_unfolding(restored, plot_derivative=True)
        for trace, reference in zip(actual.data, expected.data, strict=True):
            if trace.x[0] is not None:
                # Saved arrays retain six significant digits.
                np.testing.assert_allclose(trace.x, reference.x, rtol=1e-5)
                assert len(trace.y) == len(reference.y)
