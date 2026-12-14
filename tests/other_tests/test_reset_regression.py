"""A reset must detach both the optimizer and any cached fit report."""

import numpy as np
import pytest
from lmfit import Minimizer, Parameters

from pychemelt import Monomer, ThermalOligomer


@pytest.mark.parametrize("sample_type", [Monomer, ThermalOligomer])
def test_reset_discards_optimizer_results(sample_type):
    sample = sample_type()
    params = Parameters()
    params.add("Tm", value=50.)
    data = np.array([59., 60., 61.])
    sample.minimizer = Minimizer(lambda p: p["Tm"].value - data, params)
    sample.result = sample.minimizer.minimize()
    sample.global_fit_done = True
    if isinstance(sample, Monomer):
        sample.create_fit_report()
        assert "Tm" in sample.fit_report

    sample.reset_fittings_results()
    sample.reset_fittings_results()
    assert not sample.global_fit_done
    assert sample.result is None
    assert sample.minimizer is None
    if isinstance(sample, Monomer):
        assert sample.fit_report is None
        with pytest.raises(ValueError, match="No fit result"):
            sample.create_fit_report()
        with pytest.raises(ValueError, match="No fit result"):
            sample.calculate_confidence_intervals()
