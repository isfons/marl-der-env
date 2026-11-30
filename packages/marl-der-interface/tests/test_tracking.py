"""The PID state (error, windowed integral, derivative) shared by the PID and the policy."""

import numpy as np

from marl_der_interface import TrackingErrorFilter


def run(errors, window, offsets=None, steps=None):
    tracking = TrackingErrorFilter(window)
    steps = range(len(errors)) if steps is None else steps
    offsets = [0.0] * len(errors) if offsets is None else offsets
    states = [tracking.update(t, [e], o) for t, e, o in zip(steps, errors, offsets)]
    return (
        np.array([s.error[0] for s in states]),
        np.array([s.integral[0] for s in states]),
        np.array([s.derivative[0] for s in states]),
    )


def test_windowed_integral_derivative_and_setpoint_offset():
    _, integral, derivative = run([1.0, 3.0, 2.0, 4.0], window=3)
    np.testing.assert_allclose(integral, [1, 4, 6, 9])
    np.testing.assert_allclose(derivative, [1, 2, -1, 2])  # from 0 at the first step

    # An offset shifts the error and the integral but causes no derivative kick.
    error, integral, derivative = run(
        [1.0, 1.0, 1.0], window=2, offsets=[0.0, 0.5, 1.0]
    )
    np.testing.assert_allclose(error, [1, 1.5, 2])
    np.testing.assert_allclose(integral, [1, 2.5, 3.5])
    np.testing.assert_allclose(derivative, [1, 0, 0])


def test_memory_restarts_with_a_new_episode():
    _, integral, derivative = run([1.0, 2.0, 3.0, 4.0], window=5, steps=[0, 1, 0, 1])

    np.testing.assert_allclose(integral, [1, 3, 3, 7])
    np.testing.assert_allclose(derivative, [1, 1, 3, 1])
