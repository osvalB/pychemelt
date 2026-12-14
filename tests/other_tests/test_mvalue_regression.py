"""Scale-factor pruning in fits with a temperature-dependent m-value."""

import numpy as np
import pytest

from pychemelt import Monomer, linear_baseline, signal_two_state_tc_unfolding


@pytest.mark.parametrize("cp_value", [None, 1.6])
@pytest.mark.parametrize("scale", [1.0, 1.08])
def test_temperature_dependent_m_with_scaling(cp_value, scale):
    t = np.linspace(20, 85, 131)
    concentrations = np.arange(0, 3, 0.5)
    signals = [
        signal_two_state_tc_unfolding(
            t + 273.15, d, 100., 333.15, 1.6, 2.6, 0.002,
            -0.1, 1.5, -0.015, 0., -0.005, 2.5, -0.025, 0.,
            linear_baseline, linear_baseline,
        )
        for d in concentrations
    ]
    signals[0] *= scale
    m = Monomer()
    m.temp_dic = {"F": [t.copy() for _ in signals]}
    m.signal_dic = {"F": signals}
    m.global_min_temp, m.global_max_temp = t.min(), t.max()
    m.set_signal("F")
    m.set_denaturant_concentrations(concentrations)
    m.select_conditions(normalise_to_global_max=False)
    m.expand_multiple_signal()
    m.estimate_baseline_parameters("linear", "linear")
    m.n_residues = 130
    m.guess_Cp()
    m.fit_thermal_unfolding_global(fit_m_dep=True, cp_value=cp_value)
    m.fit_thermal_unfolding_global_global()
    m.fit_thermal_unfolding_global_global_global(model_scale_factor=True)

    assert m.result.success
    assert m.result.params["m1"].value == pytest.approx(0.002, abs=1e-6)
    assert len(m.params_names) == len(m.global_fit_params) == len(m.result.params)
    factors = {name: value for name, value in zip(m.params_names, m.global_fit_params)
               if name.startswith("Scale factor")}
    if scale == 1.0:
        assert not factors
    else:
        assert len(factors) == 1
        name, value = next(iter(factors.items()))
        assert name.endswith("ID: 0")
        assert value == pytest.approx(scale, abs=1e-6)
