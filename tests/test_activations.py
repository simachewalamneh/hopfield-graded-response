import numpy as np
import pytest
from hopfield_graded import TanhActivation, ArcTanActivation


@pytest.mark.parametrize("act", [TanhActivation(), ArcTanActivation()])
def test_inverse_and_integral(act):
    v = np.linspace(-0.95, 0.95, 21)
    assert np.allclose(act.g(act.ginv(v)), v, atol=1e-9)
    # numerical derivative of the integral equals g^-1
    h = 1e-6
    num = (act.int_ginv(v + h) - act.int_ginv(v - h)) / (2 * h)
    assert np.allclose(num, act.ginv(v), atol=1e-5)
    assert act.int_ginv(np.array([0.0]))[0] == pytest.approx(0.0, abs=1e-12)
    assert np.all(act.int_ginv(v) >= -1e-12)  # zero at 0, positive elsewhere


@pytest.mark.parametrize("act", [TanhActivation(), ArcTanActivation()])
def test_integral_from_arg_matches(act):
    x = np.linspace(-3, 3, 13)
    assert np.allclose(act.int_ginv_from_arg(x), act.int_ginv(act.g(x)), atol=1e-8)
