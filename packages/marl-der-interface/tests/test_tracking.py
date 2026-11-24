import numpy as np
import pytest

from marl_der_interface import TrackingErrorFilter


def run(errors, window=3, offsets=None, steps=None):
    tracking = TrackingErrorFilter(window)
    steps = range(len(errors)) if steps is None else steps
    offsets = [0.0] * len(errors) if offsets is None else offsets
    return [tracking.update(t, [e], o) for t, e, o in zip(steps, errors, offsets)]


def test_integral_is_the_sum_of_the_last_window_errors():
    states = run([1.0, 2.0, 3.0, 4.0, 5.0], window=3)

    np.testing.assert_allclose([s.integral[0] for s in states], [1, 3, 6, 9, 12])


def test_derivative_is_the_change_of_error_from_zero_at_the_first_step():
    states = run([1.0, 3.0, 2.0])

    np.testing.assert_allclose([s.derivative[0] for s in states], [1, 2, -1])


def test_offset_shifts_error_and_integral_but_not_derivative():
    plain = run([1.0, 1.0, 1.0, 1.0], window=2)
    shifted = run([1.0, 1.0, 1.0, 1.0], window=2, offsets=[0.0, 0.5, 0.5, 1.0])

    np.testing.assert_allclose([s.error[0] for s in shifted], [1, 1.5, 1.5, 2])
    # The integral remembers the offsets of the last two steps only.
    np.testing.assert_allclose([s.integral[0] for s in shifted], [1, 2.5, 3, 3.5])
    assert [s.derivative[0] for s in shifted] == [s.derivative[0] for s in plain]


def test_repeated_step_returns_the_same_state_without_counting_twice():
    tracking = TrackingErrorFilter(3)
    tracking.update(0, [1.0])
    first = tracking.update(1, [2.0])
    again = tracking.update(1, [5.0])

    assert again is first
    assert tracking.update(2, [1.0]).integral[0] == pytest.approx(4.0)


def test_step_going_back_starts_a_new_episode():
    states = run([1.0, 2.0, 3.0, 4.0], window=5, steps=[0, 1, 0, 1])

    assert states[2].integral[0] == pytest.approx(3.0)
    assert states[2].derivative[0] == pytest.approx(3.0)
    assert states[3].integral[0] == pytest.approx(7.0)


def test_a_counter_that_never_goes_back_keeps_the_memory():
    # An edge in continuous operation: no reset, the window keeps sliding.
    states = run([1.0] * 50, window=4, steps=range(1000, 1050))

    assert states[-1].integral[0] == pytest.approx(4.0)


def test_houses_are_independent():
    tracking = TrackingErrorFilter(2)
    tracking.update(0, [1.0, -1.0])
    state = tracking.update(1, [2.0, 0.0])

    np.testing.assert_allclose(state.integral, [3.0, -1.0])
    np.testing.assert_allclose(state.derivative, [1.0, 1.0])


def test_window_must_be_positive():
    with pytest.raises(ValueError):
        TrackingErrorFilter(0)
