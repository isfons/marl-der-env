import numpy as np
from observer_testkit import make_measurements, make_params

from marl_der_interface import FEATURES, STATIC_FEATURES, Observer, ObserverSpec


def test_one_house_alone_sees_what_it_sees_among_others():
    # An edge observes one house; training observes all of them together.
    spec = ObserverSpec(
        names=tuple(FEATURES) + tuple(STATIC_FEATURES), delta_temp=2.0, window=4
    )
    params = make_params(3)
    together = Observer(spec, params)
    alone = [Observer(spec, params.agent(i)) for i in range(3)]
    rng = np.random.default_rng(1)
    for step in range(30):
        m = make_measurements(3, step, rng)
        joint = together.observe(m)
        for i, observer in enumerate(alone):
            np.testing.assert_array_equal(observer.observe(m.agent(i))[0], joint[i])
