"""
Module for fitting of thermal unfolding curves with three states.

Tests the fitting methods used by ThermalOligomer for their capabilities of fitting to simulated data
"""

import numpy as np

from pychemelt.utils.fitting import (
    fit_oligomer_unfolding_three_states_single_slopes,
    fit_oligomer_unfolding_three_states_shared_slopes_many_signals,
    fit_oligomer_unfolding_three_states_many_signals,
    evaluate_need_to_refit_three_state
)

from pychemelt.utils.math import constant_baseline_only_temp as constant_baseline

from pychemelt.utils.signals import (
    map_three_state_model_to_signal_fx
)

# Centralized test constants
RNG_SEED = 2
TEMP_START = 20.0
TEMP_STOP = 90.0
N_TEMPS = 150
CONCS = np.arange(10, 120, 15)*1e-6

# Model / ground-truth parameters
DHm_VAL_1 = 200
DHm_VAL_2 = 200
Tm_VAL_1 = 50 + 273.15
Tm_VAL_2 = 70 + 273.15

INTERCEPT_I = 100
INTERCEPT_N = 80
INTERCEPT_U = 120

rng = np.random.default_rng(RNG_SEED)

def_params = {
    'DH1': DHm_VAL_1,
    'DH2': DHm_VAL_2,
    'T1': Tm_VAL_1,
    'T2': Tm_VAL_2,
    'bI': INTERCEPT_I,
    'p1_N': INTERCEPT_N,
    'p2_N': 0,
    'p3_N': 0,
    'p1_U': INTERCEPT_U,
    'p2_U': 0,
    'p3_U': 0,
    'baseline_N_fx':constant_baseline,
    'baseline_U_fx':constant_baseline,
    "Cp1": 1,
    'CpTh': 2,
}

concs = CONCS

# Calculate signal range for proper y-axis scaling
temp_range  = np.linspace(TEMP_START, TEMP_STOP, N_TEMPS)
temp_range_K = temp_range + 273.15

params_monomer_monomeric = def_params.copy()
params_dimer_monomeric = def_params.copy()
params_trimer_monomeric = def_params.copy()
params_trimer_monomeric['T1'] += 15

params_tetramer_monomeric = def_params.copy()
params_tetramer_monomeric['T1'] += 15

params_dimer_dimeric = def_params.copy()
params_trimer_trimeric = def_params.copy()
params_trimer_trimeric['T1'] -= 5
params_trimer_trimeric['T2'] += 10

expected_monomer_monomeric = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]
expected_dimer_monomeric = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]
expected_trimer_monomeric = [Tm_VAL_1+15, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]
expected_tetramer_monomeric = [Tm_VAL_1+15, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]
expected_dimer_dimeric = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]
expected_trimer_trimeric = [Tm_VAL_1-5, DHm_VAL_1, Tm_VAL_2+10, DHm_VAL_2]


def test_fit_monomer_unfolding_three_states_single_slopes_constant():
    signal_fx = map_three_state_model_to_signal_fx("Monomer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_monomer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100]   + [1e-5]*(3*len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3]*(3*len(concs))

    kwargs = {
        'list_of_temperatures' : temp_list,
        'list_of_signals' : signal_list,
        'oligomer_concentrations' : concs,
        'signal_fx' : signal_fx,
        'baseline_native_fx':constant_baseline,
        'baseline_unfolded_fx':constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # Fit with fixed Tm1 and Tm2
    
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()
    
    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH1 and dh2
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH


def test_fit_dimer_unfolding_three_states_single_slopes_constant():
    signal_fx = map_three_state_model_to_signal_fx("Dimer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_dimer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()



    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH

    


def test_fit_trimer_unfolding_three_states_single_slopes_constant():
    signal_fx = map_three_state_model_to_signal_fx("Trimer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_trimer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = expected_trimer_monomeric + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1+10,
        t2=Tm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH

    

def test_fit_tetramer_unfolding_three_states_single_slopes_constant():
    signal_fx = map_three_state_model_to_signal_fx("Tetramer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_tetramer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = expected_tetramer_monomeric + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)
    
    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()



    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)
    
    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)
    
    # End of - Fit with fixed dH


def test_fit_dimer_dimeric_unfolding_three_states_single_slopes_constant():
    signal_fx = map_three_state_model_to_signal_fx("Dimer_dimeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_dimer_dimeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002 * 1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] * len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    expected_dimer_dimeric = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH


def test_fit_trimer_trimeric_unfolding_three_states_single_slopes_constant():
    signal_fx = map_three_state_model_to_signal_fx("Trimer_trimeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_trimer_trimeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002 * 1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] * len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    expected_trimer_trimeric = [Tm_VAL_1-5, DHm_VAL_1, Tm_VAL_2+10, DHm_VAL_2]

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1-5,
        t2=Tm_VAL_2+5,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_single_slopes(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH


# Test fitting global slope

def test_fit_monomer_unfolding_three_states_shared_slopes_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Monomer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_monomer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100]   + [1e-5]*(3*len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3]*(3*len(concs))

    kwargs = {
        'list_of_temperatures' : temp_list,
        'list_of_signals' : signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations' : concs,
        'signal_fx' : signal_fx,
        'baseline_native_fx':constant_baseline,
        'baseline_unfolded_fx':constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH
    
def test_fit_dimer_unfolding_three_states_shared_slopes_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Dimer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_dimer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()



    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH

def test_fit_trimer_unfolding_three_states_shared_slopes_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Trimer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_trimer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()



    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH

def test_fit_tetramer_unfolding_three_states_shared_slopes_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Tetramer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_tetramer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = expected_tetramer_monomeric + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()


    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)

    # End of - Fit with fixed dH

def test_fit_dimer_dimeric_unfolding_three_states_shared_slopes_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Dimer_dimeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_dimer_dimeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH

def test_fit_trimer_trimeric_unfolding_three_states_shared_slopes_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Trimer_trimeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_trimer_trimeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] *len(concs) + [INTERCEPT_U] * len(concs) + [INTERCEPT_I] * len(concs)
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # Fit with fixed Tm
    p0_tm = p0.copy()
    low_bounds_tm = low_bounds.copy()
    high_bounds_tm = high_bounds.copy()



    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_tm,
        low_bounds=low_bounds_tm,
        high_bounds=high_bounds_tm,
        t1=Tm_VAL_1,
        t2=Tm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed Tm

    # Fit with fixed dH
    p0_dh = p0.copy()
    low_bounds_dh = low_bounds.copy()
    high_bounds_dh = high_bounds.copy()

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_shared_slopes_many_signals(
        initial_parameters=p0_dh,
        low_bounds=low_bounds_dh,
        high_bounds=high_bounds_dh,
        dh1=DHm_VAL_1,
        dh2=DHm_VAL_2,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # End of - Fit with fixed dH

# Test fitting global slope and baselines

def test_fit_monomer_unfolding_three_states_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Monomer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_monomer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N, INTERCEPT_U, INTERCEPT_I]
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [-1e2] * 3
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * 3

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    # Fit scale factor

    scale_factors = [1 for _ in range(len(signal_list) - 1)]
    scale_factors_low = [0.5882 for _ in range(len(signal_list) - 1)]
    scale_factors_high = [1.7 for _ in range(len(signal_list) - 1)]

    p0 = np.concatenate([p0, scale_factors])
    low_bounds = np.concatenate([low_bounds, scale_factors_low])
    high_bounds = np.concatenate([high_bounds, scale_factors_high])

    scale_factor_exclude_ids = [len(signal_list) - 1]

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        model_scale_factor=True,
        scale_factor_exclude_ids = scale_factor_exclude_ids,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_monomer_monomeric, rtol=0.1, atol=0)

    

def test_fit_dimer_unfolding_three_states_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Dimer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_dimer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N, INTERCEPT_U, INTERCEPT_I]
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [-1e2] * 3
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * 3

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    # Fit scale factor

    scale_factors = [1 for _ in range(len(signal_list) - 1)]
    scale_factors_low = [0.5882 for _ in range(len(signal_list) - 1)]
    scale_factors_high = [1.7 for _ in range(len(signal_list) - 1)]

    p0 = np.concatenate([p0, scale_factors])
    low_bounds = np.concatenate([low_bounds, scale_factors_low])
    high_bounds = np.concatenate([high_bounds, scale_factors_high])

    scale_factor_exclude_ids = [len(signal_list) - 1]

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        model_scale_factor=True,
        scale_factor_exclude_ids=scale_factor_exclude_ids,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_monomeric, rtol=0.1, atol=0)

    

def test_fit_trimer_unfolding_three_states_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Trimer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_trimer_monomeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N, INTERCEPT_U, INTERCEPT_I]
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [-1e2] * 3
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * 3

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    # Fit scale factor

    scale_factors = [1 for _ in range(len(signal_list) - 1)]
    scale_factors_low = [0.5882 for _ in range(len(signal_list) - 1)]
    scale_factors_high = [1.7 for _ in range(len(signal_list) - 1)]

    p0 = np.concatenate([p0, scale_factors])
    low_bounds = np.concatenate([low_bounds, scale_factors_low])
    high_bounds = np.concatenate([high_bounds, scale_factors_high])

    scale_factor_exclude_ids = [len(signal_list) - 1]

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        model_scale_factor=True,
        scale_factor_exclude_ids=scale_factor_exclude_ids,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_monomeric, rtol=0.1, atol=0)

    

def test_fit_tetramer_unfolding_three_states_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Tetramer_monomeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_tetramer_monomeric)
        # Add gaussian error to signal
        y += rng.normal(0, 0.002*1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = expected_tetramer_monomeric + [INTERCEPT_N, INTERCEPT_U, INTERCEPT_I]
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [-1e2] * 3
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * 3

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)

    # Fit scale factor

    scale_factors = [1 for _ in range(len(signal_list) - 1)]
    scale_factors_low = [0.5882 for _ in range(len(signal_list) - 1)]
    scale_factors_high = [1.7 for _ in range(len(signal_list) - 1)]

    p0 = np.concatenate([p0, scale_factors])
    low_bounds = np.concatenate([low_bounds, scale_factors_low])
    high_bounds = np.concatenate([high_bounds, scale_factors_high])

    scale_factor_exclude_ids = [len(signal_list) - 1]

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        model_scale_factor=True,
        scale_factor_exclude_ids=scale_factor_exclude_ids,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_tetramer_monomeric, rtol=0.3, atol=0)


def test_fit_dimer_dimeric_unfolding_three_states_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Dimer_dimeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_dimer_dimeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002 * 1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N, INTERCEPT_U, INTERCEPT_I]
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [-1e2] * 3
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * 3

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    expected_dimer_dimeric = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)

    # Fit scale factor

    scale_factors = [1 for _ in range(len(signal_list) - 1)]
    scale_factors_low = [0.5882 for _ in range(len(signal_list) - 1)]
    scale_factors_high = [1.7 for _ in range(len(signal_list) - 1)]

    p0 = np.concatenate([p0, scale_factors])
    low_bounds = np.concatenate([low_bounds, scale_factors_low])
    high_bounds = np.concatenate([high_bounds, scale_factors_high])

    scale_factor_exclude_ids = [len(signal_list) - 1]

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        model_scale_factor=True,
        scale_factor_exclude_ids=scale_factor_exclude_ids,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_dimer_dimeric, rtol=0.1, atol=0)


def test_fit_trimer_trimeric_unfolding_three_states_many_signals_constant():
    signal_fx = map_three_state_model_to_signal_fx("Trimer_trimeric_intermediate")

    signal_list = []
    temp_list = []

    for C in concs:
        y = signal_fx(temp_range_K, C, **params_trimer_trimeric)

        # Add gaussian error to signal
        y += rng.normal(0, 0.002 * 1e-3, len(y))

        signal_list.append(y)
        temp_list.append(temp_range)

    p0 = expected_trimer_trimeric + [INTERCEPT_N, INTERCEPT_U, INTERCEPT_I]
    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [-1e2] * 3
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * 3

    kwargs = {
        'list_of_temperatures': temp_list,
        'list_of_signals': signal_list,
        'signal_ids': [0 for _ in range(len(signal_list))],
        'oligomer_concentrations': concs,
        'signal_fx': signal_fx,
        'baseline_native_fx': constant_baseline,
        'baseline_unfolded_fx': constant_baseline,
    }

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        **kwargs
    )

    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

    # Fit scale factor

    scale_factors = [1 for _ in range(len(signal_list) - 1)]
    scale_factors_low = [0.5882 for _ in range(len(signal_list) - 1)]
    scale_factors_high = [1.7 for _ in range(len(signal_list) - 1)]

    p0 = np.concatenate([p0, scale_factors])
    low_bounds = np.concatenate([low_bounds, scale_factors_low])
    high_bounds = np.concatenate([high_bounds, scale_factors_high])

    scale_factor_exclude_ids = [len(signal_list) - 1]

    global_fit_params, cov, predicted_lst, _, _ = fit_oligomer_unfolding_three_states_many_signals(
        initial_parameters=p0,
        low_bounds=low_bounds,
        high_bounds=high_bounds,
        model_scale_factor=True,
        scale_factor_exclude_ids=scale_factor_exclude_ids,
        **kwargs
    )


    np.testing.assert_allclose(global_fit_params[:4], expected_trimer_trimeric, rtol=0.1, atol=0)

def test_refit_three_state_model_constant():

    p0 = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2] + [INTERCEPT_N] * len(concs) + [INTERCEPT_U] * len(concs) + [
        INTERCEPT_I] * len(concs)

    # Test refitting of three state model Tm1 and Tm2 overlapping and DH1 adn DH2 too close

    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    global_fit_params = p0.copy()

    global_fit_params[0] = -5
    global_fit_params[2] = -5

    low_bounds[1] = DHm_VAL_1 - 5
    high_bounds[1] = DHm_VAL_1 + 5

    low_bounds[3] = DHm_VAL_2 - 5
    high_bounds[3] = DHm_VAL_2 + 5

    re_fit, _, _, _ = evaluate_need_to_refit_three_state(
        global_fit_params,
        high_bounds,
        low_bounds,
        p0,
        check_dh=True,
        check_tm=True,
    )

    assert re_fit == True

    # Test refitting of three state model Tm1 and Tm2 too close

    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    global_fit_params = p0.copy()

    global_fit_params[0] = 80
    global_fit_params[2] = 60

    low_bounds[0] = 80 - 5
    high_bounds[0] = 80 + 5

    low_bounds[2] = 60 - 5
    high_bounds[2] = 60 + 5

    re_fit, _, _, _ = evaluate_need_to_refit_three_state(
        global_fit_params,
        high_bounds,
        low_bounds,
        p0,
        check_dh=True,
        check_tm=True,
    )

    assert re_fit == True

    # Test refitting of three state model baseline parameter too close

    low_bounds = [TEMP_START, DHm_VAL_1 - 100, TEMP_START, DHm_VAL_2 - 100] + [1e-5] * (3 * len(concs))
    high_bounds = [TEMP_STOP, DHm_VAL_1 + 100, TEMP_STOP, DHm_VAL_2 + 100] + [1e3] * (3 * len(concs))

    global_fit_params = p0.copy()

    low_bounds[4] = INTERCEPT_N - 1
    high_bounds[4] = INTERCEPT_N + 1

    re_fit, _, _, _ = evaluate_need_to_refit_three_state(
        global_fit_params,
        high_bounds,
        low_bounds,
        p0,
        check_dh=True,
        check_tm=True,
    )

    assert re_fit == True


def test_three_state_refit_respects_explicit_limits_for_crossed_temperatures():
    lower = [320, 100, 325, 150]
    upper = [340, 200, 345, 250]
    # The two fitted temperatures fall in the overlap, in reverse order.
    params = [335, 199, 330, 249]
    _, _, new_lower, new_upper = evaluate_need_to_refit_three_state(
        params, upper, lower, params, check_tm=False, check_dh=False
    )
    np.testing.assert_array_equal(new_lower, lower)
    np.testing.assert_array_equal(new_upper, upper)
