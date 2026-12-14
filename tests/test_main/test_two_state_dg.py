"""Check the two-state free-energy curve independently of the optimizer."""

import numpy as np
import pytest

from pychemelt import Monomer, ThermalOligomer


@pytest.mark.parametrize("sample_type", [Monomer, ThermalOligomer])
@pytest.mark.parametrize("cp_value", [None, 0.0, 1.6], ids=["fitted", "fixed-zero", "fixed"])
@pytest.mark.parametrize("international", [False, True], ids=["kcal", "kJ"])
def test_two_state_dg_uses_correct_heat_capacity(sample_type, cp_value, international):
    sample = sample_type()
    if isinstance(sample, ThermalOligomer):
        sample.set_model("Dimer")
    if international:
        sample.set_units("international")

    factor = 4.184 if international else 1.0
    tm = 333.15
    dh = 100.0 * factor
    cp = (1.2 if cp_value is None else cp_value) * factor
    sample.fixed_cp = cp_value is not None
    sample.cp_value = cp if sample.fixed_cp else None

    # A fixed Cp is omitted from the fit vector. The next value is the
    # monomer m-value or the oligomer native baseline intercept.
    other = 2.6 * factor if isinstance(sample, Monomer) else 24.0
    sample.global_fit_params = [tm if international else 60.0, dh]
    if not sample.fixed_cp:
        sample.global_fit_params.append(cp)
    sample.global_fit_params.append(other)
    sample.create_dg_df()

    # Compute ΔG from ΔH(T) and ΔS(T) over the full temperature grid.
    t = np.arange(0, 150, 0.5) + 273.15
    enthalpy = dh + cp * (t - tm)
    entropy = dh / tm + cp * np.log(t / tm)
    np.testing.assert_allclose(sample.dg_df.iloc[:, 0], enthalpy - t * entropy, atol=1e-10)
