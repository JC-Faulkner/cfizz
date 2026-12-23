"""Check the documented P(s) convention and the public Cooler pipeline."""

import numpy as np
import pytest

from cfizz.analyze import distance


def test_power_law_exponent_and_fit_quality():
    x = np.arange(1, 51) * 100_000
    y = 5 * x ** -1.5
    np.testing.assert_allclose(distance.fit_power_law(x, y), [5, 1.5, 1])
    noisy = y * np.linspace(0.8, 1.1, len(x))
    amplitude, alpha, r2 = distance.fit_power_law(x, noisy)
    residuals = np.log(noisy) - np.log(amplitude * x ** -alpha)
    assert r2 == pytest.approx(1 - np.mean(residuals**2) / np.var(np.log(noisy)))


def test_segments_use_valid_observations_and_signed_slopes():
    x = np.arange(1, 21) * 100_000
    y = 2 * x ** -1.5
    y[:3] = [np.nan, 0, np.inf]
    fit = distance.fit_decay_alpha_segments(x, y, segments=[(0, .6), (.6, 2)])
    assert np.isnan(fit['slope_0-0.6Mb'])
    assert fit['slope_0.6-2Mb'] == pytest.approx(-1.5)
    assert fit['alpha_raw'] == pytest.approx(1.5)
    assert fit['R2_raw'] == pytest.approx(1)
    assert np.isnan(distance.fit_power_law(np.ones(4), np.arange(4))[1])


def test_distance_endpoints_and_single_window():
    matrix = np.arange(16).reshape(4, 4)
    d, y = distance.calculate_distance_decay(matrix, 1000)
    np.testing.assert_array_equal(d, [1000, 2000, 3000])
    np.testing.assert_allclose(y, [6, 4.5, 3])
    d, y = distance.calculate_distance_decay(matrix, 1000, max_distance=2000)
    np.testing.assert_array_equal(d, [1000, 2000])
    assert distance.calculate_decay_rate(1 / d, d, window_size=2) == pytest.approx(1)
