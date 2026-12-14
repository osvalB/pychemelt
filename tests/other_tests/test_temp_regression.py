"""Temperature windows can be changed without losing selected observations."""

import numpy as np
import pytest

from pychemelt import Monomer, ThermalOligomer


def make_sample(cls, si=False):
    s = cls()
    t = np.arange(20., 91.)
    s.signal_dic = {"A": [t, 2*t], "B": [3*t, 4*t]}
    s.temp_dic = {key: [t.copy(), t.copy()] for key in s.signal_dic}
    s.set_signal(["A", "B"])
    if si:
        s.set_units("international")
    if cls is Monomer:
        s.set_denaturant_concentrations([0., 1.])
    else:
        s.set_concentrations([1e-6, 2e-6])
    return s


@pytest.mark.parametrize("cls", [Monomer, ThermalOligomer])
@pytest.mark.parametrize("si", [False, True])
def test_widen_and_move_window(cls, si):
    s = make_sample(cls, si)
    s.select_conditions([True, False])
    original = s.signal_to_df()
    s.set_temperature_range(40, 70)
    assert len(s.temp_lst_multiple[0][0]) == 31
    s.set_temperature_range(75, 90)
    assert len(s.temp_lst_multiple[0][0]) == 16
    s.set_temperature_range(20, 90)
    assert s.signal_to_df().equals(original)
    s.expand_multiple_signal()
    assert all(len(t) == 71 for t in s.temp_lst_expanded)


def test_reselect_after_normalized_window():
    s = make_sample(Monomer)
    s.select_conditions(normalise_to_global_max=True)
    s.set_temperature_range(40, 70)
    s.set_temperature_range(20, 90)
    assert s.signal_lst_multiple[1][1][-1] == pytest.approx(100)
    s.select_conditions([False, True], normalise_to_global_max=False)
    s.set_temperature_range(20, 90)
    np.testing.assert_array_equal(s.signal_lst_multiple[1][0], 4*np.arange(20., 91.))


def test_widen_after_json_round_trip(tmp_path):
    s = make_sample(Monomer)
    s.select_conditions(normalise_to_global_max=False)
    full = s.signal_to_df()
    s.set_temperature_range(40, 70)
    path = tmp_path / "session.json"
    s.save_state_as_json(path)
    loaded = Monomer()
    loaded.load_state_from_json(path)
    loaded.set_temperature_range(20, 90)
    assert loaded.signal_to_df().equals(full)
