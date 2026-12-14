"""Regression tests for monomer fits with transitions outside the scan."""
import numpy as np

from pychemelt import Monomer as Sample
from pychemelt.utils.signals import signal_two_state_tc_unfolding

from pychemelt.utils.math import linear_baseline
import pytest

DHm_VAL = 76.4
Tm_VAL = 145
Cp0_VAL = 0.7
M_VAL = 1.5

def_params = { 
    'DHm': DHm_VAL,
    'Tm': Tm_VAL + 273.15,
    'Cp0': Cp0_VAL,
    'm0': M_VAL,
    'm1': 0,
    'p1_N': 0,
    'p2_N': 99.46,
    'p3_N': -0.844,
    'p4_N': -0.5,
    
    'p1_U': 0,
    'p2_U': 0.03,
    'p3_U': 0.156,  
    'p4_U': 0.67,
    'baseline_N_fx':linear_baseline,
    'baseline_U_fx':linear_baseline
}

def_concs = [2,2.5,3.5,4.5,5.5,6]

scalings_factors = np.array([1,0.95,1,1.1,1,1])

def aux_create_pychem_sim(params,concs,signal_error=0.0005):

    # Calculate signal range for proper y-axis scaling
    temp_range = np.linspace(20, 95, 61)
    temp_range_K = temp_range + 273.15
    signal_list = []
    temp_list   = []

    for i,D in enumerate(concs):

        y = signal_two_state_tc_unfolding(temp_range_K, D, **params)

        rng = np.random.default_rng(2)

        # Add gaussian error to signal
        y += rng.normal(0, signal_error, len(y)) # Small error

        # Add gaussian error to PROTEIN concentration
        y *= scalings_factors[i]

        signal_list.append(y)
        temp_list.append(temp_range)

    pychem_sim = Sample()

    pychem_sim.signal_dic['Fluo'] = signal_list
    pychem_sim.temp_dic['Fluo']   = [temp_range for _ in range(len(concs))]

    pychem_sim.conditions = concs

    pychem_sim.global_min_temp = np.min(temp_range)
    pychem_sim.global_max_temp = np.max(temp_range)

    pychem_sim.set_denaturant_concentrations()

    pychem_sim.set_signal('Fluo')

    pychem_sim.select_conditions(normalise_to_global_max=False)
    pychem_sim.expand_multiple_signal()

    return pychem_sim


@pytest.mark.parametrize(
    "perturbation, pre_fit", [(0.0, True), (1e-8, True), (1e-8, False)]
)
def test_hyperstable_fit(perturbation, pre_fit):
    sample = aux_create_pychem_sim(def_params, def_concs)
    sample.pre_fit = pre_fit
    # A change much smaller than the simulated noise used to move the final
    # fitted Tm from 145 °C to 57 °C on the same machine.
    sample.signal_lst_multiple[0][0][0] += perturbation
    sample.estimate_derivative()
    sample.guess_Tm()
    sample.n_residues = 130
    sample.guess_initial_parameters("linear", "linear", 16, 16)

    sample.fit_thermal_unfolding_global()
    sample.fit_thermal_unfolding_global_global()
    expected = [Tm_VAL, DHm_VAL, Cp0_VAL, M_VAL]
    np.testing.assert_allclose(sample.params_df.iloc[:4, 1], expected, rtol=0.3)

    sample.fit_thermal_unfolding_global_global_global()
    np.testing.assert_allclose(sample.params_df.iloc[:4, 1], expected, rtol=0.01)
    # With scale factors fitted, residuals should be close to the noise level.
    assert np.sqrt(np.mean(sample.result.residual ** 2)) < 0.001


def test_initial_guess_respects_kelvin_and_explicit_limits():
    sample = Sample()
    sample.set_units("international")
    sample.Tms = [323.15]
    sample.dHs = [400.]
    sample.Cp0 = 3.
    sample.t_melting_init_multiple = [[363.15, 323.15]]

    sample.set_thermodynamic_params_guess(first_guess=True)
    assert sample.p0_thermodynamics[0] == pytest.approx(363.15)
    assert sample.low_bounds_thermodynamics[0] == pytest.approx(311.15)
    assert sample.high_bounds_thermodynamics[0] == pytest.approx(433.15)

    sample.set_thermodynamic_params_guess(first_guess=True, tm_limits=[310., 340.])
    assert sample.p0_thermodynamics[0] == pytest.approx(323.15)
    assert sample.low_bounds_thermodynamics[0] == 310.
    assert sample.high_bounds_thermodynamics[0] == 340.
