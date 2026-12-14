"""Baseline estimation after removal of missing measurements."""

import numpy as np

from pychemelt import ThermalOligomer


def test_baselines_normalize_each_surviving_trace_by_its_own_concentration():
    sample = ThermalOligomer()
    sample.set_model("Dimer")
    temperatures = np.linspace(20, 90, 141)
    concentrations = [1e-6, 2e-6]
    sample.temp_dic = {
        name: [temperatures.copy() for _ in concentrations] for name in ["A", "B"]
    }
    sample.signal_dic = {
        name: [c * (offset + temperatures) for c in concentrations]
        for name, offset in [("A", 10.), ("B", 30.)]
    }
    sample.signal_dic["A"][1][10] = np.nan
    sample.temp_dic["B"][0][120:122] = np.nan
    sample.set_signal(["A", "B"])
    sample.set_concentrations(concentrations)
    sample.select_conditions()
    sample.expand_multiple_signal()

    sample.estimate_baseline_parameters("linear", "linear")

    assert [len(trace) for trace in sample.signal_lst_expanded] == [141, 140, 139, 141]
    np.testing.assert_allclose(sample.second_param_Ns_per_signal, np.ones((2, 2)))
    # The unfolded signal of a dimer is normalized by two subunits.
    np.testing.assert_allclose(sample.second_param_Us_per_signal, np.full((2, 2), 0.5))
    for i, offset in enumerate([10., 30.]):
        for j, concentration in enumerate(concentrations):
            np.testing.assert_allclose(
                sample.signal_lst_multiple[i][j],
                concentration * (offset + sample.temp_lst_multiple[i][j]),
            )
