"""Overall three-state free energies must match the fitted reaction scheme."""

import numpy as np
import pytest

from pychemelt import ThermalOligomer
from pychemelt.utils.rates import eq_constant_thermo


@pytest.mark.parametrize(
    "native, intermediate, count",
    [
        ("Monomer", "monomeric", 1),
        ("Dimer", "monomeric", 2),
        ("Dimer", "dimeric", 1),
        ("Trimer", "monomeric", 3),
        ("Trimer", "trimeric", 1),
        ("Tetramer", "monomeric", 4),
    ],
)
@pytest.mark.parametrize("with_cp", [False, True], ids=["zero-Cp", "given-CpTh"])
@pytest.mark.parametrize("international", [False, True], ids=["kcal", "kJ"])
def test_three_state_dg(native, intermediate, count, with_cp, international):
    sample = ThermalOligomer()
    sample.set_model(native, intermediate)
    if international:
        sample.set_units("international")

    factor = 4.184 if international else 1.0
    dh1, dh2 = 110 * factor, 65 * factor
    cp1, cp2 = (0.8 * factor, 0.5 * factor) if with_cp else (0.0, 0.0)
    sample.cp_value = cp1 + count * cp2 if with_cp else None
    sample.fixed_cp = with_cp
    tm1, tm2 = (328.15, 343.15) if international else (55.0, 70.0)
    sample.global_fit_params = [tm1, dh1, tm2, dh2]
    if with_cp:
        sample.global_fit_params.append(cp1)
    # Without CpTh, the fifth parameter is a baseline intercept.
    sample.global_fit_params.append(24.0)

    sample.create_dg_df()

    # N -> count I -> unfolded gives K_overall = K1 * K2**count.
    t = np.arange(0, 150, 0.5) + 273.15
    r = sample.gas_cst
    k1 = eq_constant_thermo(t, dh1, 328.15, cp1, gas_cst=r)
    k2 = eq_constant_thermo(t, dh2, 343.15, cp2, gas_cst=r)
    expected = -r * t * (np.log(k1) + count * np.log(k2))
    np.testing.assert_allclose(sample.dg_df.iloc[:, 0], expected, atol=1e-10)
    np.testing.assert_allclose(sample.dg_df.iloc[:, 1], t if international else t - 273.15)
