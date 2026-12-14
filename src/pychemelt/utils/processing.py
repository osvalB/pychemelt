"""
This module contains helper functions to process data
Author: Osvaldo Burastero
"""
import re
import os
import json
import numpy as np
import pandas as pd
import itertools

from collections import Counter

from .math import (
    shift_temperature, 
    relative_errors,
    temperature_to_celsius,
    temperature_to_kelvin,
    constant_baseline,
    linear_baseline,
    quadratic_baseline,
    exponential_baseline
)

from .fitting import (
    fit_line_robust,
    fit_quadratic_robust,
    fit_exponential_robust,
    fit_thermal_unfolding,
    baseline_fx_name_to_req_params
)


from .signals import (
    signal_two_state_t_unfolding,
)

from .palette import VIRIDIS

from .constants import R_gas

__all__ = [
    'set_param_bounds',
    'expand_temperature_list',
    'clean_conditions_labels',
    'subset_signal_by_temperature',
    'guess_Tm_from_derivative',
    'estimate_signal_baseline_params',
    'fit_local_thermal_unfolding_to_signal_lst',
    're_arrange_predictions',
    're_arrange_params',
    'subset_data',
    'get_colors_from_numeric_values',
    'combine_sequences',
    'adjust_value_to_interval',
    'oligomer_number',
    'parse_number',
    'are_all_strings_numeric',
    'is_float',
    'transform_to_list',
    'ci_dict_to_summary_df',
    're_arrange_loo_initial_params',
    'find_baseline_params',
    'JsonEncoder',
    'BASELINE_FX_DIC',
    'set_condition_indexes_to_false'
]

BASELINE_FX_DIC = {
    'constant': constant_baseline,
    'linear': linear_baseline,
    'quadratic': quadratic_baseline,
    'exponential': exponential_baseline
}

def transform_to_list(element_or_list):

    """

    Parameters
    ----------
    element_or_list : bool, str, int, float, list,  or numpy array
        The input element or list to be transformed into a list.

    Returns
    -------
    list or None
        A list containing the input element if it is not already a list, or the input itself if it is None, a numpy array, or a list.

    Raises
    ------
    ValueError
        If the input is not a boolean, string, integer, float, list, numpy array

    """

    if element_or_list is None or isinstance(element_or_list, list) or isinstance(element_or_list, np.ndarray):
        return element_or_list

    if isinstance(element_or_list, (bool,str,int,float,os.PathLike)):
        return [element_or_list]

    else:
        raise ValueError(f"Expected a boolean, string, list or None, but got {type(element_or_list)}")

def set_param_bounds(p0,param_names):
    """
    Generate heuristic lower and upper bounds for fitting parameters based on initial guesses.

    Parameters
    ----------
    p0 : array-like
        Initial parameter guesses.
    param_names : list of str
        Names of the parameters to apply specific logic (e.g., non-negative constraints).

    Returns
    -------
    tuple
        (low_bounds, high_bounds) as lists of numeric values.
    """
    low_bounds = []
    high_bounds = []

    for p in p0:

        if -0.1 < p < 0.1:

            low_bounds.append(-10)
            high_bounds.append(10)

        elif -1 < p < 1:

            low_bounds.append(-1e2)
            high_bounds.append(1e2)

        elif p >= 1:

            low_bounds.append(p/1e3)
            high_bounds.append(p*1e3)

        else:

            low_bounds.append(p*1e3)
            high_bounds.append(p/1e3)

    # Set low bounds to zero for specific parameters
    # For example for all parameters containing 'exp'

    for i,p in enumerate(param_names):

        c1 = 'intercept' in p and 'native' in p
        c2 = 'exponential_coefficient' in p
        c3 = 'pre_exponential_factor' in p
        c4 = low_bounds[i] < 0

        if (c1 or c2 or c3) and c4:

            low_bounds[i] = 0

    return low_bounds, high_bounds

def expand_temperature_list(temp_lst,signal_lst):

    """
    Expand the temperature list to match the length of the signal list.

    Parameters
    ----------
    temp_lst : list
        List of temperatures
    signal_lst : list
        List of signals

    Returns
    -------
    list
        Expanded temperature list
    """

    if len(temp_lst) < len(signal_lst):
        temp_lst = [temp_lst[0] for _ in signal_lst]

    return temp_lst


def delete_words_appearing_more_than_five_times(strings):
    """
    Deletes words that appear more than 5 times from a list of strings.

    Parameters
    ----------
    strings : list of str
        List of strings.

    Returns
    -------
    list of str
        List of strings with frequent words removed.
    """
    all_words = " ".join(strings).split()
    word_counts = Counter(all_words)
    words_to_remove = {word for word, count in word_counts.items() if count > 5}
    cleaned_strings = [
        " ".join(word for word in string.split() if word not in words_to_remove)
        for string in strings
    ]
    return cleaned_strings


def remove_letter_number_combinations(text):
    """
    Removes any combination of a single letter followed by one or two digits (e.g., A1, B10, D5) from the input string.

    Parameters
    ----------
    text : str
        The input string from which patterns should be removed.

    Returns
    -------
    str
        The cleaned string with all matching patterns removed.
    """
    # Pattern: one letter (case-insensitive) followed by 1 or 2 digits, as a whole word
    pattern = r'\b[A-Za-z]\d{1,2}\b'
    cleaned_text = re.sub(pattern, '', text)
    # Optionally remove extra spaces left behind
    return re.sub(r'\s{2,}', ' ', cleaned_text).strip()


def remove_numbers_after_letter(text):
    """
    Removes all numbers coming after a letter until an underscore or space appears.

    Parameters
    ----------
    text : str
        The input string.

    Returns
    -------
    str
        The cleaned string.
    """

    pattern = r'(?<=[A-Za-z])\d+(?=[_\s])'

    return re.sub(pattern, '', text)


def remove_non_numeric_char(input_string):
    """
    Remove all non-numeric characters except dots from a string.

    Parameters
    ----------
    input_string : str
        Input string

    Returns
    -------
    str
        String with non-numeric characters (except dots) removed
    """

    return re.sub(r'[^\d.]', '', input_string)

def adjust_value_to_interval(value,lower_bound,upper_bound,shift):

    """
    Verify that a value is within the specified bounds.
    If the value is outside the bounds, adjust it to the nearest bound.
    Parameters
    ----------
    value : float
        The value to be adjusted.
    lower_bound : float
        The lower bound of the interval.
    upper_bound : float
        The upper bound of the interval.
    shift : float
        How much to shift the value if it is outside the bounds.
    """

    if value < lower_bound:
        return lower_bound + shift
    elif value > upper_bound:
        return upper_bound - shift
    else:
        return value


def clean_conditions_labels(conditions):
    """
    Clean the conditions labels by removing unwanted characters and patterns.

    Parameters
    ----------
    conditions : list
        List of condition strings.

    Returns
    -------
    list
        List of cleaned condition strings.
    """
    conditions = [text.replace("_", " ") for text in conditions]
    conditions = delete_words_appearing_more_than_five_times(conditions)
    conditions = [remove_letter_number_combinations(text) for text in conditions]
    conditions = [remove_numbers_after_letter(text)       for text in conditions]
    conditions = [remove_non_numeric_char(text)           for text in conditions]

    # Try to convert to float or return 0
    for i, text in enumerate(conditions):
        try:
            conditions[i] = float(text)
        except ValueError:
            conditions[i] = 0.0

    return conditions


def subset_signal_by_temperature(signal_lst, temp_lst, min_temp, max_temp):
    """
    Subset the signal and temperature lists based on the specified temperature range.

    Parameters
    ----------
    signal_lst : list
        List of signal arrays.
    temp_lst : list
        List of temperature arrays.
    min_temp : float
        Minimum temperature for subsetting.
    max_temp : float
        Maximum temperature for subsetting.

    Returns
    -------
    tuple
        Tuple containing the subsetted signal and temperature lists.
    """

    # Limit the signal to the temperature range
    subset_signal = [s[np.logical_and(t >= min_temp, t <= max_temp)] for s,t in zip(signal_lst,temp_lst)]
    subset_temp   = [t[np.logical_and(t >= min_temp, t <= max_temp)] for t in temp_lst]

    return subset_signal, subset_temp

def guess_Tm_from_derivative(temp_lst, deriv_lst, x1, x2):
    """
    Estimate the melting temperature (Tm) by finding the extremum of the first derivative.

    Parameters
    ----------
    temp_lst : list of np.ndarray
        Temperature arrays for each dataset.
    deriv_lst : list of np.ndarray
        First derivative of the signal for each dataset.
    x1 : float
        Lower buffer from the temperature edges to exclude noise/artifacts.
    x2 : float
        Upper buffer from the temperature edges to define the baseline median window.

    Returns
    -------
    list of float
        Estimated Tm values for each dataset.
    """

    t_melting_init = []

    for sd,t in zip(deriv_lst,temp_lst):

        min_t = np.min(t)
        max_t = np.max(t)

        # max_t - min_t can't be lower than x2
        if (max_t - min_t) < x2:
            raise ValueError('The temperature range is too small to estimate the Tm. ' \
            'Please increase the range or decrease x2.')

        der_temp_init = sd[np.logical_and(t < min_t + x2, t > min_t + x1)]
        der_temp_end  = sd[np.logical_and(t < max_t - x1, t > max_t - x2)]

        med_init = np.median(der_temp_init, axis=0)
        med_end  = np.median(der_temp_end,  axis=0)

        mid_value = (med_init + med_end) / 2
        mid_value = mid_value * np.where(mid_value > 0, 1, -1)

        der_temp  = sd[np.logical_and(t > min_t + x1, t < max_t - x1)]
        temp_temp = t[np.logical_and(t > min_t + x1, t < max_t - x1)]

        der_temp = np.add(der_temp, mid_value)

        max_der = np.abs(np.max(der_temp, axis=0))
        min_der = np.abs(np.min(der_temp, axis=0))

        idx = np.argmax(der_temp) if max_der > min_der else np.argmin(der_temp)

        t_melting_init.append(temp_temp[idx])

    return t_melting_init

def estimate_signal_baseline_params(
    signal_lst,
    temp_lst,
    native_baseline_type,
    unfolded_baseline_type,
    window_range_native=12,
    window_range_unfolded=12,
    oligomer_number=1):
        
    """
    Estimate the baseline parameters for the sample

    Parameters
    ---------
    signal_lst : list of np.ndarray
        List of signal arrays
    temp_lst : list of np.ndarray
        List of temperature arrays
    window_range_native : float or tuple(float, float)
        If scalar, use temperatures lower than min(temp) + window_range_native.
        If tuple, use only temperatures inside (low, high).
    window_range_unfolded : float or tuple(float, float)
        If scalar, use temperatures higher than max(temp) - window_range_unfolded.
        If tuple, use only temperatures inside (low, high).
    native_baseline_type : str
        options: 'constant', 'linear', 'quadratic', 'exponential'
    unfolded_baseline_type : str
        options: 'constant', 'linear', 'quadratic', 'exponential'
    oligomer_number : int
        number of subunits in the oligomer

    Returns
    -------
    tuple
        Lists of estimated parameters (p1Ns, p1Us, p2Ns, p2Us, p3Ns, p3Us).
    """

    def _build_window_mask(temp, window, state_name):
        # Scalar window: use edge-based range; tuple/list of length 2: use explicit temperature interval.
        if isinstance(window, (tuple, list, np.ndarray)):
            if len(window) != 2:
                raise ValueError(f"{state_name} baseline window tuple must have exactly two values.")

            low, high = float(window[0]), float(window[1])
            if high <= low:
                raise ValueError(f"{state_name} baseline window tuple must satisfy high > low.")

            mask = np.logical_and(temp >= low, temp <= high)
        else:
            width = float(window)
            if width <= 0:
                raise ValueError(f"{state_name} baseline window width must be > 0.")

            if state_name == 'native':
                mask = temp < np.min(temp) + width
            else:
                mask = temp > np.max(temp) - width

        if not np.any(mask):
            raise ValueError(
                f"No temperature points found for {state_name} baseline window {window}. "
                f"Available range is [{np.min(temp):.3f}, {np.max(temp):.3f}]."
            )

        return mask

    p1Ns  = []
    p1Us  = []
    p2Ns  = []
    p2Us  = []
    p3Ns  = []
    p3Us  = []

    for s,t in zip(signal_lst,temp_lst):

        native_mask = _build_window_mask(t, window_range_native, 'native')
        unfolded_mask = _build_window_mask(t, window_range_unfolded, 'unfolded')

        signal_native = s[native_mask]
        temp_native   = t[native_mask]

        # Shift temperature to be centered at Tref !!! defined in constants.py
        temp_native = shift_temperature(temp_native)

        signal_denat  = s[unfolded_mask]
        temp_denat    = t[unfolded_mask]

        # Shift temperature to be centered at Tref !!! defined in constants.py
        temp_denat = shift_temperature(temp_denat)

        # Correct signal for oligomeric influence
        signal_denat = signal_denat / oligomer_number

        if native_baseline_type == 'constant':

            p1N = np.median(signal_native)
            p1Ns.append(p1N)

        if unfolded_baseline_type == 'constant':

            p1U = np.median(signal_denat)
            p1Us.append(p1U)

        if native_baseline_type == 'linear':

            p2N, p1N = fit_line_robust(temp_native,signal_native)

            p2Ns.append(p2N)
            p1Ns.append(p1N)

        if unfolded_baseline_type == 'linear':

            p2U, p1U = fit_line_robust(temp_denat,signal_denat)

            p2Us.append(p2U)
            p1Us.append(p1U)

        if native_baseline_type == 'quadratic':

            p3N, p2N, p1N = fit_quadratic_robust(temp_native,signal_native)

            p3Ns.append(p3N)
            p2Ns.append(p2N)
            p1Ns.append(p1N)

        if unfolded_baseline_type == 'quadratic':

            p3U, p2U, p1U = fit_quadratic_robust(temp_denat,signal_denat)

            p3Us.append(p3U)
            p2Us.append(p2U)
            p1Us.append(p1U)

        if native_baseline_type == 'exponential':

            p1N, p2N, p3N = fit_exponential_robust(temp_native,signal_native)

            p3Ns.append(p3N)
            p2Ns.append(p2N)
            p1Ns.append(p1N)

        if unfolded_baseline_type == 'exponential':

            p1U, p2U, p3U = fit_exponential_robust(temp_denat,signal_denat)

            p3Us.append(p3U)
            p2Us.append(p2U)
            p1Us.append(p1U)

    return p1Ns, p1Us, p2Ns, p2Us, p3Ns, p3Us


def fit_local_thermal_unfolding_to_signal_lst(
    signal_lst,
    temp_lst,
    t_melting_init,
    p1_Ns,
    p1_Us,
    p2_Ns,
    p2_Us,
    p3_Ns,
    p3_Us,
    baseline_native_fx,
    baseline_unfolded_fx,
    gas_cst=R_gas):
    """
    Perform individual (local) fits for each signal curve in a list.

    Parameters
    ----------
    signal_lst : list of np.ndarray
        List of signals.
    temp_lst : list of np.ndarray
        List of temperatures.
    t_melting_init : list of float
        Initial Tm guesses.
    p1_Ns, p1_Us, p2_Ns, p2_Us, p3_Ns, p3_Us : list of float
        Estimated baseline parameters for each curve.
    baseline_native_fx : callable
        Function to calculate the native baseline.
    baseline_unfolded_fx : callable
        Function to calculate the unfolded baseline.
    gas_cst : float, optional
        Gas constant to use in calculations (default is R_gas).

    Returns
    -------
    tuple
        (Tms, dHs, predicted_lst) containing fitted parameters and signal arrays.
    """

    predicted_lst = []
    Tms           = []
    dHs           = []

    # Obtain the name of the function baseline_native_fx and baseline_unfolded_fx
    baseline_native_fx_name = baseline_native_fx.__name__
    baseline_unfolded_fx_name = baseline_unfolded_fx.__name__

    baseline_native_params = baseline_fx_name_to_req_params(baseline_native_fx_name)
    baseline_unfolded_params = baseline_fx_name_to_req_params(baseline_unfolded_fx_name)

    i = 0
    for s,t in zip(signal_lst,temp_lst):

        p0 = np.array([t_melting_init[i], 85, p1_Ns[i], p1_Us[i]])

        if baseline_native_params[0]:
            p0 = np.concatenate([p0, [p2_Ns[i]]])
        if baseline_unfolded_params[0]:
            p0 = np.concatenate([p0, [p2_Us[i]]])

        if baseline_native_params[1]:
            p0 = np.concatenate([p0, [p3_Ns[i]]])
        if baseline_unfolded_params[1]:
            p0 = np.concatenate([p0, [p3_Us[i]]])

        low_bounds  = p0.copy()
        high_bounds = p0.copy()

        low_bounds[2:]  = [x / 200 - 50 if x > 0 else 200 * x - 50 for x in low_bounds[2:]]
        high_bounds[2:] = [200 * x + 50 if x > 0 else x / 200 + 50 for x in high_bounds[2:]]

        low_bounds[0]  = np.min(t)
        high_bounds[0] = np.max(t) + 15

        low_bounds[1]  = gas_cst * 10 / R_gas
        high_bounds[1] = gas_cst * 500 / R_gas

        try:
            
            params, cov, predicted = fit_thermal_unfolding(
                list_of_temperatures=[t],
                list_of_signals=[s],
                initial_parameters=p0,
                low_bounds=low_bounds,
                high_bounds=high_bounds,
                signal_fx=signal_two_state_t_unfolding,
                baseline_native_fx=baseline_native_fx,
                baseline_unfolded_fx=baseline_unfolded_fx,
                Cp=0,
                gas_cst=gas_cst)

            rel_errors = relative_errors(params, cov)

            if rel_errors[0] < 50 and rel_errors[1] < 50:
                Tms.append(params[0])
                dHs.append(params[1])

            predicted_lst.append(predicted[0])

        except:

            pass

        i += 1

    return Tms, dHs, predicted_lst

def re_arrange_predictions(predicted_lst, n_signals, n_denaturants):
    """
    Re-arrange the flattened predictions to match the original signal list with sublists.

    Parameters
    ----------
    predicted_lst : list
        Flattened list of predicted signals of length n_signals * n_denaturants.
    n_signals : int
        Number of signal types (e.g., different wavelengths).
    n_denaturants : int
        Number of denaturant concentrations or conditions per signal.

    Returns
    -------
    list
        Re-arranged list of predicted signals of length n_signals, where each element
        is a sublist of length n_denaturants.
    """

    data = []

    for i in range(n_signals):

        data_i = predicted_lst[i*n_denaturants:(i+1)*n_denaturants]
        data.append(data_i)

    return data

def re_arrange_params(params,n_signals):
    """
    Re-arrange flattened parameters into a list of sublists grouped by signal.

    Parameters
    ----------
    params : list or np.ndarray
        Flattened list of parameters.
    n_signals : int
        Number of signal types to group parameters by.

    Returns
    -------
    list of np.ndarray
        Re-arranged list of parameters of length n_signals containing
        parameter arrays for each signal.
    """

    n_params = int(len(params) / n_signals)

    params_arranged = []

    for i in range(n_signals):

        params_i = params[i*n_params:(i+1)*n_params]
        params_i_arr = np.array(params_i) # We need an array because later we will use them for fitting the signal dependence on denaturant concentration
        params_arranged.append(params_i_arr)

    return params_arranged

def subset_data(data,max_points):
    """
    Reduces the number of data points by repeated striding until the size is below a threshold.

    Parameters
    ----------
    data : np.ndarray
        Input data array to be subsetted.
    max_points : int
        Positive point limit. A limit of one keeps only the first available point.

    Returns
    -------
    np.ndarray
        Subsetted data array containing every $2^n$-th point of the original.
    """

    if max_points < 1:
        raise ValueError("max_points must be positive")

    # Preserve the existing stride at the threshold. A singleton cannot shrink.
    while len(data) > 1 and len(data) >= max_points:
        data = data[::2]

    return data


def get_colors_from_numeric_values(values, min_val, max_val, use_log_scale=False):
    """
    Map numeric values to colors in the VIRIDIS palette based on a specified range.

    Parameters
    ----------
    values : list or np.ndarray
        Numeric values to map to colors.
    min_val : float
        Minimum value of the range.
    max_val : float
        Maximum value of the range.
    use_log_scale : bool, optional
        Whether to use logarithmic scaling for the values, default is True.

    Returns
    -------
    list
        List of hex color codes corresponding to the input values.
    """
    values = np.array(values)
    if use_log_scale:
        min_val = np.log10(min_val)
        max_val = np.log10(max_val)
        values = np.log10(values)
    seq = np.linspace(min_val, max_val, len(VIRIDIS))
    idx = [np.argmin(np.abs(v - seq)) for v in values]

    return [VIRIDIS[i] for i in idx]


def combine_sequences(seq1, seq2):
    """
    Combine two sequences to generate all possible combinations of their elements.

    Parameters
    ----------
    seq1 : list
        First sequence of elements.
    seq2 : list
        Second sequence of elements.

    Returns
    -------
    list
        A list of tuples, where each tuple contains one element from seq1 and one from seq2.
    """
    return list(itertools.product(seq1, seq2))


def oligomer_number(model):
        """
        Get the number of subunits in the oligomer based on the model.

        Returns
        -------
        int
            The number of subunits (2 for 'Dimer', 3 for 'Trimer',
            4 for 'Tetramer', 1 otherwise).
        """
        if model in ['Dimer', 'Dimer_monomeric_intermediate', 'Dimer_dimeric_intermediate']:
            return 2
        elif model in ['Trimer','Trimer_monomeric_intermediate', 'Trimer_trimeric_intermediate']:
            return 3
        elif model in ['Tetramer', 'Tetramer_monomeric_intermediate']:
            return 4
        else:
            return 1

def parse_number(s):
    """
    Parse a string as a float, handling:
    - European decimal (comma)
    - Optional thousands separators
    - Standard decimal point

    Parameters
    ----------
    s : str
        The string to parse

    Returns
    -------
    float        The parsed number

    Raises
    ------
    ValueError    If the string cannot be parsed as a float

    """
    s = str(s).strip()

    # Remove spaces
    s = s.replace(" ", "")

    # Handle European format with thousands separator
    # e.g., '1.234,56' -> 1234.56
    if re.match(r'^\d{1,3}(\.\d{3})*,\d+$', s):
        s = s.replace('.', '').replace(',', '.')
    # Handle standard format with comma decimal: '9,99'
    elif ',' in s and '.' not in s:
        s = s.replace(',', '.')

    try:
        return float(s)
    except ValueError:
        raise ValueError(f"Cannot convert '{s}' to float")

def are_all_strings_numeric(lst):

    """

    Parameters
    ----------
    lst : list of str
        List of strings to check

    Returns
    -------
    bool
        True if all strings in the list are numeric (can contain digits, '.', '-', ','), False otherwise

    """

    for item in lst:
        if not all(char.isdigit() or char in [".", "-", ",","e"] for char in item):
            return False
    return True

def is_float(element):
    try:
        parse_number(element)
        return True
    except ValueError:
        return False
    

def ci_dict_to_summary_df(ci_dict,percentage=0.95,energy_units_str='kcal',n_digits=3):

    """
    Convert lmfit confidence interval dictionary into a summary DataFrame.

    Parameters
    ----------
    ci_dict : dict
        Dictionary containing confidence intervals for fitted parameters, typically in the format returned by lmfit.
    percentage : float, optional
        Confidence level for the intervals (default is 0.95 for 95% confidence intervals).
    energy_units_str : str, optional
        Units format for the parameters, either 'kcal' or 'kJ' (default is 'kcal').

    Returns
    -------
    pd.DataFrame
         DataFrame summarizing the confidence intervals for each parameter, with columns:
         - Parameter: Name of the fitted parameter
         - Lower_CI: Lower bound of the confidence interval
         - Value: Best-fit value of the parameter
         - Upper_CI: Upper bound of the confidence interval
    """

    tm_str = 'Tm (°C)' if energy_units_str == 'kcal' else 'Tm (K)'
    dh_str = 'ΔHm (kcal / mol)' if energy_units_str == 'kcal' else 'ΔHm (kJ / mol)'
    cp_str = 'ΔCp (kcal / mol / °C)' if energy_units_str == 'kcal' else 'ΔCp (kJ / mol / K)'
    m_str = 'm-value (kcal / mol / M)' if energy_units_str == 'kcal' else 'm-value (kJ / mol / M)'

    # If Tm is among the parameters, convert confidence intervals back to Celsius
    # and change the parameter name in the results for clarity
    if 'Tm' in ci_dict:

        ci_dict[tm_str] = []
        for sigma_val, value in ci_dict.pop('Tm'):
            if energy_units_str == 'kcal':
                value = temperature_to_celsius(value)
            else:
                value = temperature_to_kelvin(value)
            ci_dict[tm_str].append((sigma_val, value))

    # Replace DHm for ΔHm
    if 'DHm' in ci_dict:
        ci_dict[dh_str] = []
        for sigma_val, value in ci_dict.pop('DHm'):
            ci_dict[dh_str].append((sigma_val, value))

    # Replace Cp0 for ΔCp
    if 'Cp0' in ci_dict:
        ci_dict[cp_str] = []
        for sigma_val, value in ci_dict.pop('Cp0'):
            ci_dict[cp_str].append((sigma_val, value))

    # Replace m0 for m-value
    if 'm0' in ci_dict:
        ci_dict[m_str] = []
        for sigma_val, value in ci_dict.pop('m0'):
            ci_dict[m_str].append((sigma_val, value))

    rows = []

    for param, vals in ci_dict.items():

        lower = round(float(vals[0][1]), n_digits)
        best  = round(float(vals[1][1]), n_digits)
        upper = round(float(vals[2][1]), n_digits)

        rows.append({
            "Parameter": param,
            f"Lower_CI_{percentage*100}%": lower,
            "Value": best,
            f"Upper_CI_{percentage*100}%": upper,
        })

    return pd.DataFrame(rows)

def re_arrange_loo_initial_params(
        model,
        native_baseline_type,
        unfolded_baseline_type,
        i,
        id_start,
        params,
        low_bounds,
        high_bounds,
        nr_signals,
        n_corr):

    # For the global-global-global model, skip the arrangement, because all parameters are shared and there are no parameters to exclude
    if model == 'global_global_global':
        return params, low_bounds, high_bounds

    id_to_exclude = []

    # Here, we have one intercept term per dataset, 
    # maybe one slope/pre exponential term per dataset
    # and maybe one quadratic/exponential term per dataset

    # The terms are in this order, intercepts native, intercepts unfolded, slopes/pre exponential native, slopes/pre exponential unfolded, quadratic/exponential native, quadratic/exponential unfolded           
    for j in range(nr_signals):
    
        # Exclude the intercept terms for the global and global-global models
        factor = j * n_corr + i 

        id_native_intercept   = factor
        id_unfolded_intercept = id_native_intercept + nr_signals * n_corr

        id_to_exclude.append(id_native_intercept)
        id_to_exclude.append(id_unfolded_intercept)

        native_baseline_has_linear_term   = native_baseline_type in ['linear', 'quadratic','exponential']
        unfolded_baseline_has_linear_term = unfolded_baseline_type in ['linear', 'quadratic','exponential']

        # Only exclude slope terms for the global model, because the global-global and global-global-global have unique shared parameters per signal
        if model == 'global':
        
            native_baseline_has_quadratic_term   = native_baseline_type in ['quadratic','exponential']
            unfolded_baseline_has_quadratic_term = unfolded_baseline_type in ['quadratic','exponential']

            if native_baseline_has_linear_term:

                id_native_slope = 2 * nr_signals * n_corr + factor
                id_to_exclude.append(id_native_slope)

            if unfolded_baseline_has_linear_term:

                slope_u_start = (2 + native_baseline_has_linear_term) * nr_signals * n_corr
                id_unfolded_slope = slope_u_start + factor
                id_to_exclude.append(id_unfolded_slope)

            if native_baseline_has_quadratic_term:

                quad_start = (2 + native_baseline_has_linear_term + unfolded_baseline_has_linear_term) * nr_signals * n_corr
                id_native_quadratic = quad_start + factor
                id_to_exclude.append(id_native_quadratic)

            if unfolded_baseline_has_quadratic_term:

                quad_u_start = (2 + native_baseline_has_linear_term + unfolded_baseline_has_linear_term + native_baseline_has_quadratic_term) * nr_signals * n_corr
                id_unfolded_quadratic = quad_u_start + factor
                id_to_exclude.append(id_unfolded_quadratic)

    id_to_exclude = [x + id_start for x in id_to_exclude]

    # Exclude the parameters corresponding to the left-out dataset(s)
    params = np.delete(params, id_to_exclude)
    low_bounds = np.delete(low_bounds, id_to_exclude)
    high_bounds = np.delete(high_bounds, id_to_exclude)

    return params, low_bounds, high_bounds

def find_baseline_params(params_df,mode='native'):

    """
    Find the native baseline parameters in a DataFrame of fitted parameters.

    Parameters
    ----------
    params_df : pd.DataFrame
        DataFrame containing fitted parameters with a 'Parameter' column.

    Returns
    -------
    dict
        For each signal, the parameters at the lowest or highest denaturant concentration, depending on the mode ('native' or 'unfolded').
    """
    baseline_params = {}

    # Filter parameters for the specified mode
    params_df = params_df[params_df['Parameter'].str.contains(mode, case=False)].copy()

    # Extract the signal names and their corresponding denaturant concentrations
    # using the pattern 'intercept_native - 1e-08 - Fluo'

    params_df['Signal'] = params_df['Parameter'].apply(lambda x: x.split(' - ')[-1])

    def _safe_parse_denaturant(param_name):
        try:
            return float(param_name.split(' - ')[1])
        except (IndexError, ValueError, TypeError):
            return np.nan

    params_df['Denaturant'] = params_df['Parameter'].apply(_safe_parse_denaturant)

    # If there is at least one not nan, filter as required
    if params_df['Denaturant'].notna().any():

        # Filter by denaturant concentration depending on the mode
        np_fx = np.min if mode == 'native' else np.max

        den_conc = np_fx(params_df['Denaturant'])

        # Replace all np.nan with the den_conc
        params_df['Denaturant'] = params_df['Denaturant'].fillna(den_conc)
        params_df = params_df[params_df['Denaturant'] == den_conc]

    # For each signal, find the parameters corresponding to the lowest (for native) or highest (for unfolded) denaturant concentration
    # and store them in a dictionary

    # Drop duplicates and keep the first occurence
    params_df = params_df.drop_duplicates(subset=['Signal', 'Denaturant','Parameter'], keep='first')

    unq_signals = params_df['Signal'].unique()

    for signal in unq_signals:

        signal_params = params_df[params_df['Signal'] == signal]

        # If the parameter denaturant_slope_term_native or denaturant_slope_term_unfolded is present, we need to move it to the top for later 
        # compatibility when predicting the baselines
        if 'denaturant_slope_term_native - {}'.format(signal) in signal_params['Parameter'].values:
            native_slope_idx = signal_params[signal_params['Parameter'] == 'denaturant_slope_term_native - {}'.format(signal)].index[0]
            signal_params = pd.concat([signal_params.loc[[native_slope_idx]], signal_params.drop(native_slope_idx)])

        if 'denaturant_slope_term_unfolded - {}'.format(signal) in signal_params['Parameter'].values:
            unfolded_slope_idx = signal_params[signal_params['Parameter'] == 'denaturant_slope_term_unfolded - {}'.format(signal)].index[0]
            signal_params = pd.concat([signal_params.loc[[unfolded_slope_idx]], signal_params.drop(unfolded_slope_idx)])

        baseline_params[signal] = signal_params[['Value']].values.flatten()     
                
    return baseline_params

def round_to_significant_digits(arr, digits):
    rounded_arr = np.zeros_like(arr)
    for i, value in np.ndenumerate(arr):
        if np.abs(value) < np.finfo(float).eps:
            rounded_arr[i] = value  # Keep small numbers close to zero as is
        else:
            magnitude = np.power(10, digits - np.floor(np.log10(np.abs(value))) - 1)
            rounded_arr[i] = np.around(value * magnitude) / magnitude
    return rounded_arr

class JsonEncoder(json.JSONEncoder):
    
    """

    Special formating to export numpy arrays in a JSON file

    1D numpy arrays will be converted to lists

    """

    def default(self, obj):

        if isinstance(obj, pd.DataFrame):
            
            return obj.to_dict(orient='records')
        
        if isinstance(obj, np.ndarray):

            if np.issubdtype(obj.dtype, np.floating):
                obj = round_to_significant_digits(obj, 6)

            obj = obj.tolist()

            return obj
    
        return super().default(obj)


def set_condition_indexes_to_false(conditions,outliers_or_other_data):

    """
    Given a list of conditions and a list of outliers or other data, set the corresponding indexes in the conditions list to False.
    
    Parameters    
    ----------
    conditions : list of bool
        list of conditions to be modified
    outliers_or_other_data : list of str
        list of outliers or other data in the format of "1-3" for a range of conditions or "5" for a single condition. 
        The indexes in the conditions list will be set to False based on this list. They start at 1.
    Returns
    -------
    list of bool
        modified list of conditions with the specified indexes set to False.

    Notes
    ----
    The function assumes that the conditions list is 0-indexed, while the outliers_or_other_data list is 1-indexed. 
    The function will convert the 1-indexed values to 0-indexed before modifying the conditions list.
    """

    for i in outliers_or_other_data:
        if "-" in i:
            start, end = map(int, i.split("-"))
            for j in range(start, end + 1):
                conditions[j - 1] = False
        else:
            conditions[int(i) - 1] = False    

    return conditions