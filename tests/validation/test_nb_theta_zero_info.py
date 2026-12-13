"""nb_theta_mle when the Newton step divides by an information of exactly zero.

sceptre's C++ (`compute_nb_size_param_functions.cpp`, `nb_theta_mle`) divides
doubles: 0/0 is NaN, the loop ends and the warning sends `estimate_theta` to
the method of moments; a nonzero score over zero gives an infinite theta, on
which boost's digamma throws and `estimate_theta` keeps the pilot.
"""

import numpy as np
import pytest

from pysceptre.glm import nb_theta as nb


@pytest.fixture(params=[True, False], ids=["compiled", "numpy"])
def route(request, monkeypatch):
    if request.param and not nb._compiled_ok():
        pytest.skip("compiled pass unavailable")
    monkeypatch.setattr(nb, "_COMPILED_OK", request.param)
    return request.param


def _inputs():
    y = np.array([0.0, 1.0, 3.0, 0.0, 2.0, 5.0, 1.0, 0.0])
    mu = np.array([0.5, 1.5, 2.0, 0.25, 1.0, 4.0, 1.0, 0.75])
    unique_y, y_inverse = nb._unique_counts(y)
    return y, mu, unique_y, y_inverse


def test_zero_over_zero_is_nan_with_a_warning(route):
    y, mu, unique_y, y_inverse = _inputs()
    # theta = 2**60 absorbs every y and mu, so score and info are both exactly 0.0
    t0 = 2.0**60
    assert nb._nb_score(t0, mu, y, unique_y, y_inverse) == 0.0
    assert nb._nb_info(t0, mu, y, unique_y, y_inverse) == 0.0
    theta, warning = nb.nb_theta_mle(
        t0, y, mu, 50, np.finfo(float).eps ** 0.25, unique_y, y_inverse
    )
    assert np.isnan(theta) and warning


def test_nonzero_over_zero_keeps_the_pilot(monkeypatch):
    y, mu, unique_y, y_inverse = _inputs()
    monkeypatch.setattr(nb, "_COMPILED_OK", False)
    monkeypatch.setattr(nb, "_nb_score", lambda *a: 1.0)
    monkeypatch.setattr(nb, "_nb_info", lambda *a: 0.0)
    with pytest.raises(OverflowError):
        nb.nb_theta_mle(1.0, y, mu, 50, 1e-4, unique_y, y_inverse)
    # on the last pass the loop ends first, with an infinite theta and a warning
    theta, warning = nb.nb_theta_mle(1.0, y, mu, 2, 1e-4, unique_y, y_inverse)
    assert np.isinf(theta) and warning
    estimate, method = nb.estimate_theta(y, mu, dfr=6.0)
    assert method == 3 and estimate == nb.nb_theta_pilot_est(y, mu)
