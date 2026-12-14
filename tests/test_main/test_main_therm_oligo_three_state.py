"""
Module for thermal unfolding simulation and testing with given concentration and model parameters.

This module includes functionalities for simulating thermal unfolding using the ThermalOligomer class,
applying two-state models for signal mapping, baseline estimation, and curve fitting. Various test
functions are provided to validate the implementation, including parameter fitting for monomer
models and scaling behaviors.

Classes:
    ThermalOligomer: Represents the system for thermal unfolding simulations and parameter fitting.

Notes
-----
- The tests rely on seeded random number generators for reproducible results.
- Thermal unfolding behaviors can accommodate different baselines (linear, exponential).
- The module utilizes the `pytest` library for test development.

"""

import numpy as np

import pytest

from pychemelt.thermal_oligomer import ThermalOligomer

from pychemelt.utils.math import linear_baseline_only_temp as linear_baseline
from pychemelt.utils.math import exponential_baseline_only_temp as exponential_baseline

from pychemelt.utils.signals import (
    map_three_state_model_to_signal_fx
)


# Centralized test constants
RNG_SEED = 2
TEMP_START = 25
TEMP_STOP = 85
N_TEMPS = 150
CONCS = np.array([10,25,40,55])*1e-6
MAX_POINTS = 60
slope_position = 4 + 3 * len(CONCS)


# Model / ground-truth parameters
DHm_VAL_1 = 200
DHm_VAL_2 = 250

DHm_VAL_1_TRIMER_TRIMERIC = 300
DHm_VAL_2_TRIMER_TRIMERIC = 300

Tm_VAL_1 = 55  # Monomer
Tm_VAL_1_TRIMER_TRIMERIC = 40
Tm_VAL_1_DIMER = 60  # Dimer: +5 degrees
Tm_VAL_1_TRIMER = 65  # Trimer: +10 degrees
Tm_VAL_1_TETRAMER = 70  # Tetramer: +15 degrees
Tm_VAL_2 = 70

INTERCEPT_I = 18

INTERCEPT_N = 24
SLOPE_N = -0.27

INTERCEPT_U = 2
PRE_EXP_U = 80.5
EXPONENT_U = 0.0224

rng = np.random.default_rng(RNG_SEED)

def_params = {
    'DH1': DHm_VAL_1,
    'DH2': DHm_VAL_2,
    'T1': Tm_VAL_1+273.15,
    'T2': Tm_VAL_2+273.15,
    'bI': INTERCEPT_I,
    'p1_N': INTERCEPT_N,
    'p2_N': SLOPE_N,
    'p3_N': 0,
    'p1_U': INTERCEPT_U,
    'p2_U': PRE_EXP_U,
    'p3_U': EXPONENT_U,
    'baseline_N_fx':linear_baseline,
    'baseline_U_fx':exponential_baseline,
    "Cp1": 1,
    'CpTh': 2,
}

dimer_params = def_params.copy()
dimer_params['T1'] = Tm_VAL_1_DIMER + 273.15

trimer_params = def_params.copy()
trimer_params['T1'] = Tm_VAL_1_TRIMER + 273.15

tetramer_params = def_params.copy()
tetramer_params['T1'] = Tm_VAL_1_TETRAMER + 273.15

def_params_dimer_dimeric = def_params.copy()
INTERCEPT_I_DIMER_DIMERIC = 35
def_params_dimer_dimeric['bI'] = INTERCEPT_I_DIMER_DIMERIC

def_params_trimer_trimeric = def_params.copy()
INTERCEPT_I_TRIMER_TRIMERIC = 35
def_params_trimer_trimeric['bI'] = INTERCEPT_I_TRIMER_TRIMERIC
def_params_trimer_trimeric['T1'] = Tm_VAL_1_TRIMER_TRIMERIC + 273.15
def_params_trimer_trimeric['DH1'] = DHm_VAL_1_TRIMER_TRIMERIC
def_params_trimer_trimeric['DH2'] = DHm_VAL_2_TRIMER_TRIMERIC

concs = CONCS

def aux_create_pychem_sim(params,concs, model, intermediate):

    signal_fx = map_three_state_model_to_signal_fx(model + "_" + intermediate + "_intermediate")

    # Calculate signal range for proper y-axis scaling
    temp_range  = np.linspace(TEMP_START, TEMP_STOP, N_TEMPS)
    temp_range_K = temp_range + 273.15

    signal_list = []
    temp_list   = []

    # Use a seeded Generator for reproducible noise in tests
    rng = np.random.default_rng(2)

    for C in concs:

        y = signal_fx(temp_range_K, C, **params)

        max_y = np.max(y)

        # Add gaussian error to signal
        y += rng.normal(0, max_y*1e-4, len(y)) # Small error (seeded)

        signal_list.append(y)
        temp_list.append(temp_range)

    pychem_sim = ThermalOligomer()

    pychem_sim.signal_dic['Fluo'] = signal_list
    pychem_sim.temp_dic['Fluo']   = [temp_range for _ in range(len(concs))]

    pychem_sim.set_model(model, intermediate)

    pychem_sim.conditions = concs

    pychem_sim.global_min_temp = np.min(temp_range)
    pychem_sim.global_max_temp = np.max(temp_range)

    pychem_sim.set_concentrations()

    pychem_sim.set_signal('Fluo')

    pychem_sim.select_conditions()
    pychem_sim.expand_multiple_signal()

    pychem_sim.estimate_baseline_parameters(
        native_baseline_type='linear',
        unfolded_baseline_type='exponential'
    )

    return pychem_sim

# Test scaling case for close signals

# Using concentrations close to each other in order to trigger non-scaling
scale_concs = [0.999999999999999, 1.00000000000000000001]

pychem_sim_scaling = aux_create_pychem_sim(def_params, scale_concs, "Monomer", "monomeric")

# Using concentrations close to each other in order to trigger non-scaling
conc = np.array([10])*1e-6

pychem_sim_one_conc = aux_create_pychem_sim(def_params, conc, "Monomer", "monomeric")
monomer_concs = np.array([40,50,60])*1e-6
monomer_sim = aux_create_pychem_sim(def_params, monomer_concs, "Monomer", "monomeric") 


dimer_sim = aux_create_pychem_sim(dimer_params, concs, "Dimer", "monomeric")
trimer_sim = aux_create_pychem_sim(trimer_params, concs, "Trimer", "monomeric")
tetramer_sim = aux_create_pychem_sim(tetramer_params, concs, "Tetramer", "monomeric")


dimer_sim_dimeric = aux_create_pychem_sim(def_params_dimer_dimeric, concs, "Dimer", "dimeric")
trimer_sim_trimeric = aux_create_pychem_sim(def_params_trimer_trimeric, concs, "Trimer", "trimeric")

def test_fit_thermal_unfolding_three_state_global_global_global_scaling():

    pychem_sim_scaling.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    assert pychem_sim_scaling.params_df is not None


@pytest.mark.parametrize("scale", [False, True])
def test_three_state_optimizer_tracks_each_fit(scale):
    sample = aux_create_pychem_sim(def_params, CONCS[:2], "Monomer", "monomeric")
    sample.fit_thermal_unfolding_three_state_global(t1_init=55, t2_init=70)
    previous = sample.result

    for fit, kwargs in (
        (sample.fit_thermal_unfolding_three_state_global_global, {}),
        (sample.fit_thermal_unfolding_three_state_global_global_global, {"model_scale_factor": scale}),
    ):
        fit(**kwargs)
        assert sample.result is not previous
        assert sample.minimizer.result is sample.result
        assert len(sample.result.params) == len(sample.params_df)
        predicted = np.concatenate(sample.predicted_lst_multiple[0])
        observed = np.concatenate(sample.signal_lst_expanded)
        np.testing.assert_allclose(sample.result.residual, predicted - observed, atol=1e-12)
        previous = sample.result


# Test not scaling for one concentration




def test_fit_thermal_unfolding_three_state_global_global_global_scaling_one_conc():

    pychem_sim_one_conc.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    assert pychem_sim_one_conc.params_df is not None

# Testing Monomer_monomeric model


def test_fit_thermal_unfolding_three_state_global_monomer_monomeric():

    # local slopes and baselines
    expected = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    monomer_sim.fit_thermal_unfolding_three_state_global()

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4,1], expected, rtol=0.2)

    # Given T1 and T2

    monomer_sim.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1, t2_init=Tm_VAL_2)

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    #Only given T1

    monomer_sim.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1)

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # Only given T2

    monomer_sim.fit_thermal_unfolding_three_state_global(t2_init=Tm_VAL_2)

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed Tm limits

    monomer_sim.fit_thermal_unfolding_three_state_global(tm_limits=[Tm_VAL_1-12, Tm_VAL_1+10, Tm_VAL_2-12, Tm_VAL_2+10])

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed dh limits

    monomer_sim.fit_thermal_unfolding_three_state_global(dh_limits=[100, 500, 100, 500])

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)


@pytest.mark.parametrize(
    "guesses", [{}, {"t1_init": 51}, {"t2_init": 70}, {"t1_init": 55, "t2_init": 70}]
)
def test_three_state_user_limits_survive_initialization_and_sharing(guesses, monkeypatch):
    # The unconstrained first transition is at 55 °C and 200 kcal/mol.
    tm_limits = [[49, 53], [68, 72]]
    dh_limits = [[120, 155], [180, 220]]
    lower = [49, 120, 68, 180]
    upper = [53, 155, 72, 220]
    sample = aux_create_pychem_sim(def_params, CONCS[:2], "Monomer", "monomeric")

    # Check the grid fits too, before their results become starting guesses.
    from pychemelt import thermal_oligomer
    fit = thermal_oligomer.fit_oligomer_unfolding_three_states_single_slopes

    def check_fit(**kwargs):
        output = fit(**kwargs)
        params = output[3].params
        for i, name in enumerate(("Tm1", "DHm1", "Tm2", "DHm2")):
            offset = 273.15 if name.startswith("Tm") else 0
            assert params[name].min == pytest.approx(lower[i] + offset)
            assert params[name].max == pytest.approx(upper[i] + offset)
        return output

    monkeypatch.setattr(thermal_oligomer, fit.__name__, check_fit)
    sample.fit_thermal_unfolding_three_state_global(tm_limits=tm_limits, dh_limits=dh_limits, **guesses)
    for stage in (None, sample.fit_thermal_unfolding_three_state_global_global,
                  sample.fit_thermal_unfolding_three_state_global_global_global):
        if stage is not None:
            stage()
        np.testing.assert_allclose(sample.low_bounds[:4], lower)
        np.testing.assert_allclose(sample.high_bounds[:4], upper)
        assert np.all(sample.global_fit_params[:4] >= lower)
        assert np.all(sample.global_fit_params[:4] <= upper)


def test_three_state_impossible_temperature_limits():
    sample = aux_create_pychem_sim(def_params, CONCS[:2], "Monomer", "monomeric")
    with pytest.raises(ValueError, match="Tm1 < Tm2"):
        sample.fit_thermal_unfolding_three_state_global(tm_limits=[[68, 72], [49, 53]])


@pytest.mark.parametrize(
    "options, message",
    [
        ({"tm_limits": [[55, 55], [68, 72]]}, "tm_limits lower bound"),
        ({"dh_limits": [[100, 200], [220, 180]]}, "dh_limits lower bound"),
        ({"t1_init": 110}, "No starting temperatures"),
    ],
)
def test_invalid_three_state_starting_ranges(options, message):
    sample = aux_create_pychem_sim(def_params, CONCS[:2], "Monomer", "monomeric")
    with pytest.raises(ValueError, match=message):
        sample.fit_thermal_unfolding_three_state_global(**options)


def test_overlapping_three_state_limits_reject_invalid_predictions(monkeypatch):
    from pychemelt import thermal_oligomer

    sample = aux_create_pychem_sim(def_params, CONCS[:2], "Monomer", "monomeric")
    starts = []

    def invalid_fit(initial_parameters, list_of_signals, **kwargs):
        starts.append(initial_parameters[[0, 2]].copy())
        predictions = [np.full_like(trace, np.nan) for trace in list_of_signals]
        return initial_parameters, None, predictions, None, None

    monkeypatch.setattr(
        thermal_oligomer, "fit_oligomer_unfolding_three_states_single_slopes", invalid_fit
    )
    # The grid midpoints are reversed, but the outer endpoints are ordered.
    with pytest.raises(ValueError, match="finite residuals"):
        sample.fit_thermal_unfolding_three_state_global(tm_limits=[[54, 60], [51, 56]])
    np.testing.assert_allclose(starts, [[54 + 273.15, 56 + 273.15]])


def test_fit_thermal_unfolding_three_state_global_global_monomer_monomeric():
    expected = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    monomer_sim.fit_thermal_unfolding_three_state_global()

    monomer_sim.fit_thermal_unfolding_three_state_global_global()
    
    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_global_monomer_monomeric():
    expected = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, INTERCEPT_N, INTERCEPT_U, INTERCEPT_I, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    monomer_sim.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    np.testing.assert_allclose(monomer_sim.params_df.iloc[:4, 1], expected[:4], rtol=0.2)

# Testing Dimer_monomeric model


def test_fit_thermal_unfolding_three_state_global_dimer_monomeric():
    # local slopes and baselines

    expected = [Tm_VAL_1_DIMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    dimer_sim.fit_thermal_unfolding_three_state_global()

    np.testing.assert_allclose(dimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # Given T1 and T2

    dimer_sim.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1_DIMER, t2_init=Tm_VAL_2)

    np.testing.assert_allclose(dimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed Tm limits

    dimer_sim.fit_thermal_unfolding_three_state_global(
        tm_limits=[Tm_VAL_1_DIMER - 12, Tm_VAL_1_DIMER + 10, Tm_VAL_2 - 12, Tm_VAL_2 + 10])

    np.testing.assert_allclose(dimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed dh limits

    dimer_sim.fit_thermal_unfolding_three_state_global(dh_limits=[100, 500, 100, 500])

    np.testing.assert_allclose(dimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_dimer_monomeric():
    expected = [Tm_VAL_1_DIMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    dimer_sim.fit_thermal_unfolding_three_state_global()

    dimer_sim.fit_thermal_unfolding_three_state_global_global()

    np.testing.assert_allclose(
        dimer_sim.params_df.iloc[[0, 1, 2, 3, slope_position, slope_position + 1, slope_position + 2], 1], 
        expected, rtol=0.21)


def test_fit_thermal_unfolding_three_state_global_global_global_dimer_monomeric():
    expected = [Tm_VAL_1_DIMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, 
                INTERCEPT_N, INTERCEPT_U, INTERCEPT_I, SLOPE_N, PRE_EXP_U, EXPONENT_U
                ]

    dimer_sim.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    np.testing.assert_allclose(dimer_sim.params_df.iloc[:10, 1], expected, rtol=0.2)


# Testing Trimer_monomeric model


def test_fit_thermal_unfolding_three_state_global_trimer_monomeric():
    # local slopes and baselines

    expected = [Tm_VAL_1_TRIMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    trimer_sim.fit_thermal_unfolding_three_state_global()

    np.testing.assert_allclose(trimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # Given T1 and T2

    trimer_sim.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1_TRIMER, t2_init=Tm_VAL_2)

    np.testing.assert_allclose(trimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed Tm limits

    trimer_sim.fit_thermal_unfolding_three_state_global(
        tm_limits=[Tm_VAL_1_TRIMER - 12, Tm_VAL_1_TRIMER + 20, Tm_VAL_2 - 12, Tm_VAL_2 + 20])

    np.testing.assert_allclose(trimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed dh limits

    trimer_sim.fit_thermal_unfolding_three_state_global(dh_limits=[100, 500, 100, 500])

    np.testing.assert_allclose(trimer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_trimer_monomeric():
    expected = [Tm_VAL_1_TRIMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    trimer_sim.fit_thermal_unfolding_three_state_global()

    trimer_sim.fit_thermal_unfolding_three_state_global_global()

    np.testing.assert_allclose(trimer_sim.params_df.iloc[[0, 1, 2, 3, slope_position, slope_position + 1, slope_position + 2], 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_global_trimer_monomeric():
    expected = [Tm_VAL_1_TRIMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, INTERCEPT_N, INTERCEPT_U, INTERCEPT_I, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    trimer_sim.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    np.testing.assert_allclose(trimer_sim.params_df.iloc[:10, 1], expected, rtol=0.2)


# Testing Tetramer_monomeric model


def test_fit_thermal_unfolding_three_state_global_tetramer_monomeric():
    # local slopes and baselines

    expected = [Tm_VAL_1_TETRAMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    tetramer_sim.fit_thermal_unfolding_three_state_global()

    np.testing.assert_allclose(tetramer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    
    # Given T1 and T2

    tetramer_sim.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1_TETRAMER, t2_init=Tm_VAL_2)

    np.testing.assert_allclose(tetramer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)
    """
    # fixed Tm limits

    tetramer_sim.fit_thermal_unfolding_three_state_global(
        tm_limits=[Tm_VAL_1_TETRAMER - 12, Tm_VAL_1_TETRAMER + 16, Tm_VAL_2 - 12, Tm_VAL_2 + 16])

    np.testing.assert_allclose(tetramer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed dh limits

    tetramer_sim.fit_thermal_unfolding_three_state_global(dh_limits=[100, 300, 100, 300])

    np.testing.assert_allclose(tetramer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)
    """

def test_fit_thermal_unfolding_three_state_global_global_tetramer_monomeric():
    expected = [Tm_VAL_1_TETRAMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    tetramer_sim.fit_thermal_unfolding_three_state_global()

    tetramer_sim.fit_thermal_unfolding_three_state_global_global()

    np.testing.assert_allclose(tetramer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_global_tetramer_monomeric():
    expected = [Tm_VAL_1_TETRAMER, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    tetramer_sim.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    np.testing.assert_allclose(tetramer_sim.params_df.iloc[:4, 1], expected, rtol=0.2)



# Testing Dimer_dimeric model


def test_fit_thermal_unfolding_three_state_global_dimer_dimeric():
    # local slopes and baselines

    expected = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2]

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global()

    np.testing.assert_allclose(dimer_sim_dimeric.params_df.iloc[:4, 1], expected, rtol=0.2)

    # Given T1 and T2

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1, t2_init=Tm_VAL_2)

    np.testing.assert_allclose(dimer_sim_dimeric.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed Tm limits

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global(tm_limits=[Tm_VAL_1 - 12, Tm_VAL_1 + 20, Tm_VAL_2 - 12, Tm_VAL_2 + 20])

    np.testing.assert_allclose(dimer_sim_dimeric.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed dh limits

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global(dh_limits=[100, 500, 100, 500])

    np.testing.assert_allclose(dimer_sim_dimeric.params_df.iloc[:4, 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_dimer_dimeric():
    expected = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global()

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global_global()

    np.testing.assert_allclose(dimer_sim_dimeric.params_df.iloc[[0, 1, 2, 3, slope_position, slope_position + 1, slope_position + 2], 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_global_dimer_dimeric():
    expected = [Tm_VAL_1, DHm_VAL_1, Tm_VAL_2, DHm_VAL_2, INTERCEPT_N, INTERCEPT_U, INTERCEPT_I_DIMER_DIMERIC, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    dimer_sim_dimeric.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    np.testing.assert_allclose(dimer_sim_dimeric.params_df.iloc[:10, 1], expected, rtol=0.2)


# Testing Trimer_trimeric model


def test_fit_thermal_unfolding_three_state_global_trimer_trimeric():
    # local slopes and baselines

    expected = [Tm_VAL_1_TRIMER_TRIMERIC, DHm_VAL_1_TRIMER_TRIMERIC, Tm_VAL_2, DHm_VAL_2_TRIMER_TRIMERIC]

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global()

    np.testing.assert_allclose(trimer_sim_trimeric.params_df.iloc[:4, 1], expected, rtol=0.2)

    # Given T1 and T2

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global(t1_init=Tm_VAL_1_TRIMER_TRIMERIC, t2_init=Tm_VAL_2)

    np.testing.assert_allclose(trimer_sim_trimeric.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed Tm limits

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global(
        tm_limits=[Tm_VAL_1_TRIMER_TRIMERIC - 12, Tm_VAL_1_TRIMER_TRIMERIC + 10, Tm_VAL_2 - 12, Tm_VAL_2 + 10])

    np.testing.assert_allclose(trimer_sim_trimeric.params_df.iloc[:4, 1], expected, rtol=0.2)

    # fixed dh limits

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global(dh_limits=[100, 500, 100, 500])

    np.testing.assert_allclose(trimer_sim_trimeric.params_df.iloc[:4, 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_trimer_trimeric():
    expected = [Tm_VAL_1_TRIMER_TRIMERIC, DHm_VAL_1_TRIMER_TRIMERIC, Tm_VAL_2, DHm_VAL_2_TRIMER_TRIMERIC, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global()

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global_global()

    np.testing.assert_allclose(trimer_sim_trimeric.params_df.iloc[[0, 1, 2, 3, slope_position, slope_position + 1, slope_position + 2], 1], expected, rtol=0.2)


def test_fit_thermal_unfolding_three_state_global_global_global_trimer_trimeric():
    expected = [Tm_VAL_1_TRIMER_TRIMERIC, DHm_VAL_1_TRIMER_TRIMERIC, Tm_VAL_2, DHm_VAL_2_TRIMER_TRIMERIC, INTERCEPT_N, INTERCEPT_U, INTERCEPT_I_TRIMER_TRIMERIC, SLOPE_N, PRE_EXP_U, EXPONENT_U]

    trimer_sim_trimeric.fit_thermal_unfolding_three_state_global_global_global(model_scale_factor=True)

    np.testing.assert_allclose(trimer_sim_trimeric.params_df.iloc[:10, 1], expected, rtol=0.2)



@pytest.mark.parametrize("units, label, offset", [("default", "°C", 0), ("international", "K", 273.15)])
def test_three_state_parameter_table_temperature_units(units, label, offset):
    sample = aux_create_pychem_sim(def_params, CONCS[:2], "Monomer", "monomeric")
    sample.set_units(units)
    sample.fit_thermal_unfolding_three_state_global(t1_init=55 + offset, t2_init=70 + offset)

    for stage in (None, sample.fit_thermal_unfolding_three_state_global_global,
                  sample.fit_thermal_unfolding_three_state_global_global_global):
        if stage is not None:
            stage()
        rows = sample.params_df.iloc[[0, 2]]
        assert rows["Parameter"].tolist() == [f"Tm1 ({label})", f"Tm2 ({label})"]
        np.testing.assert_allclose(rows["Value"], np.array([55., 70.]) + offset, atol=1)
        assert (rows["Fitting low Bound"] <= rows["Value"]).all()
        assert (rows["Fitting high Bound"] >= rows["Value"]).all()
        assert rows["Fitting low Bound"].min() > offset
        assert rows["Fitting high Bound"].max() < 150 + offset
