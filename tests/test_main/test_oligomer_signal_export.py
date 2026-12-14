"""Check the signal, curve and temperature associated with every exported value."""

import numpy as np
import pytest

from pychemelt import ThermalOligomer


def make_sample(names):
    sample = ThermalOligomer()
    sample.set_concentrations([1e-6, 1e-6, 3e-6])
    for i, name in enumerate(names):
        grids = [np.linspace(20 + i, 90, 131 + i + j) for j in range(3)]
        sample.temp_dic[name] = grids
        sample.signal_dic[name] = [
            np.tanh((t - 55) / 4) + 10 * i + j for j, t in enumerate(grids)
        ]
    sample.set_signal(names)
    sample.select_conditions()
    return sample


@pytest.mark.parametrize(
    "kind, scaled",
    [("raw", False), ("raw", True), ("fitted", False), ("fitted", True), ("derivative", False)],
)
def test_export_all_channels_with_replicates_and_different_grids(kind, scaled):
    sample = make_sample(["350 nm", "330 nm"])
    sample.max_points = 100
    sample.expand_multiple_signal()
    sample.estimate_derivative()
    sample.signal_lst_multiple_scaled = [
        [2 * y for y in curves] for curves in sample.signal_lst_multiple
    ]
    # Predictions are already on the reduced temperature grid.
    sample.predicted_lst_multiple = [
        [y[::2] + 1 for y in curves] for curves in sample.signal_lst_multiple
    ]
    sample.predicted_lst_multiple_scaled = [
        [2 * y for y in curves] for curves in sample.predicted_lst_multiple
    ]

    df = sample.signal_to_df(signal_type=kind, scaled=scaled)

    assert df["Label"].unique().tolist() == sample.signal_names
    offset = 0
    for i, name in enumerate(sample.signal_names):
        for j, concentration in enumerate(sample.oligomer_concentrations):
            if kind == "derivative":
                x = sample.temp_deriv_lst_multiple[i][j]
                y = sample.deriv_lst_multiple[i][j]
            else:
                x = sample.temp_lst_multiple[i][j][::2]
                y = sample.signal_lst_multiple[i][j][::2]
                if kind == "fitted":
                    y = y + 1
                if scaled:
                    y = 2 * y
            rows = df.iloc[offset:offset + len(x)]
            assert (rows["Label"] == name).all()
            assert (rows["ID"] == j).all()
            assert (rows["Oligomer"] == concentration).all()
            np.testing.assert_array_equal(rows["Temperature"], x)
            np.testing.assert_array_equal(rows["Signal"], y)
            offset += len(x)
    assert len(df) == offset


def test_single_signal_export_keeps_existing_columns():
    df = make_sample(["Fluorescence"]).signal_to_df()
    assert list(df.columns) == ["Temperature", "Signal", "Oligomer", "ID"]
