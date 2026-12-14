"""CSV labels, replicate identities and channel alignment."""

import csv

import numpy as np
import pytest

from pychemelt import Monomer, ThermalOligomer


def write_scan(tmp_path, labels, delimiter=","):
    path = tmp_path / "curves.csv"
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter=delimiter)
        writer.writerow(["Temperature", *labels])
        for t in (30, 31):
            writer.writerow([t] + [t + 10 * j for j in range(len(labels))])
    return path


@pytest.mark.parametrize(
    "labels, expected",
    [
        (["1e-6", "2E-6", "3.5e+1"], [1e-6, 2e-6, 35]),
        (["0.1", "0.2", "0.1"], [0.1, 0.2, 0.1]),
        (["0.1", "0.2", "0.350"], [0.1, 0.2, 0.35]),
        (["0.330", "350"], [0.33, 350]),
        ([f"A{i} 0.5 M" for i in range(1, 7)], [0.5] * 6),
        (["330 nM", "350 nM", "450 nM"], [330, 350, 450]),
    ],
)
def test_csv_replicates_and_numeric_labels(tmp_path, labels, expected):
    sample = ThermalOligomer()
    assert sample.read_file(write_scan(tmp_path, labels))
    sample.set_concentrations()
    assert sample.labels == labels
    np.testing.assert_allclose(sample.oligomer_concentrations_pre, expected)
    traces = sample.signal_dic["Fluorescence"]
    np.testing.assert_array_equal(np.asarray(traces)[:, 0], 30 + 10 * np.arange(len(labels)))


@pytest.mark.parametrize("delimiter", [",", ";", "\t"])
def test_csv_reorders_channels_by_label_and_replicate(tmp_path, delimiter):
    labels = [
        "0.1 350nm", "0.2 350nm", "0.1 350nm",
        "0.2 330nm", "0.1 330nm", "0.1 330nm",
    ]
    sample = Monomer()
    assert sample.read_file(write_scan(tmp_path, labels, delimiter))
    sample.set_denaturant_concentrations()
    sample.set_signal(["350 nm", "330 nm"])
    sample.select_conditions(normalise_to_global_max=False)
    np.testing.assert_allclose(sample.denaturant_concentrations, [0.1, 0.2, 0.1])
    np.testing.assert_array_equal(
        np.array(sample.signal_lst_multiple)[:, :, 0],
        [[30, 40, 50], [70, 60, 80]],
    )


def test_csv_reorders_temperature_and_signal_together(tmp_path):
    labels = [
        "350 nm for A1 0.5 M", "Temperature", "350 nm for A2 0.5 M",
        "Temperature", "330 nm for A2 0.5 M", "Temperature", "330 nm for A1 0.5 M",
    ]
    sample = Monomer()
    assert sample.read_file(write_scan(tmp_path, labels))
    assert sample.labels == ["A1 0.5 M", "A2 0.5 M"]
    np.testing.assert_array_equal(sample.signal_dic["330 nm"], [[90, 91], [70, 71]])
    np.testing.assert_array_equal(sample.temp_dic["330 nm"], [[80, 81], [60, 61]])


@pytest.mark.parametrize(
    "labels",
    [
        ["0.1 350nm", "0.2 330nm"],
        ["0.1 350nm", "0.1 350nm", "0.1 330nm"],
        ["0.1 350nm", "0.2"],
        ["0.1 M 0.2 M", "0.3 M"],
        ["0.1 330nm 350nm"],
    ],
)
def test_ambiguous_csv_does_not_append_partial_data(tmp_path, labels):
    sample = Monomer()
    with pytest.raises(ValueError, match="CSV"):
        sample.read_file(write_scan(tmp_path, labels))
    assert sample.signal_dic == {}
    assert sample.labels == []


def test_csv_ratio_and_scattering_share_well_order(tmp_path):
    labels = [
        "Ratio 350 nm / 330 nm for A2 0.1 M", "Ratio 350 nm / 330 nm for A1 0.1 M",
        "Scattering for A1 0.1 M", "Scattering for A2 0.1 M",
    ]
    sample = Monomer()
    assert sample.read_file(write_scan(tmp_path, labels))
    assert sample.labels == ["A2 0.1 M", "A1 0.1 M"]
    assert sample.conditions == [0.1, 0.1]
    np.testing.assert_array_equal(sample.signal_dic["Scattering"], [[60, 61], [50, 51]])


def test_csv_retries_delimiter_and_ignores_non_signal_columns(tmp_path):
    # The comma in the metadata makes the first (comma-delimited) parse fail.
    path = tmp_path / "scan.csv"
    path.write_text(
        "Temperature;0.1;Derivative;Notes;0.2\n"
        "30;10;1;first, repeated;20\n"
        "31;11;2;second;21\n",
        encoding="utf-8",
    )
    sample = Monomer()
    assert sample.read_file(path)
    assert sample.conditions == [0.1, 0.2]
    np.testing.assert_array_equal(sample.signal_dic["Fluorescence"], [[10, 11], [20, 21]])


@pytest.mark.parametrize(
    "labels, message",
    [
        ([], "Expected a temperature column and at least one CSV signal"),
        (["Derivative", "S.D."], "No CSV signal data found"),
    ],
)
def test_csv_requires_a_signal_column(tmp_path, labels, message):
    with pytest.raises(ValueError, match=message):
        Monomer().read_file(write_scan(tmp_path, labels))
