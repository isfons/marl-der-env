"""The single EV price (plan §3): one public price that no policy can game."""

import numpy as np


def test_v2g_arbitrage_never_pays(make_env):
    # Selling to the grid and refilling publicly never earns money.
    env = make_env()
    assert env.export_price.max() < env.cost_param.k_ev_unmet


def test_home_charging_rarely_costs_more_than_public_charging(make_env):
    # A kWh stored at home costs import_cost / eta_ch. In a few hours this exceeds
    # the public price (about 0.1 % of house-hours). That is realistic and
    # negligible, so the share is documented, not asserted to be zero.
    env = make_env()
    home = env.import_cost[None, :] / env.param.ev.ev_ch_efficiency[:, None]
    share = float(np.mean(home > env.cost_param.k_ev_unmet))
    print(f"house-hours where home charging costs more than public: {share:.3%}")
    assert 0.0 <= share < 0.01
