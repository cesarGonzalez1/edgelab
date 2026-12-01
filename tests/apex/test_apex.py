import numpy as np
import pytest
from edgelab.apex import (ApexRules, EmpiricalTrades, ParametricTrades, simulate_eval, sweep,
                          wilson_ci)

R = ApexRules()


def test_floor_trails_then_locks():
    assert R.floor(50_000) == 48_000
    assert R.floor(51_000) == 49_000
    assert R.floor(52_100) == 50_100
    assert R.floor(60_000) == 50_100  # locked
    assert R.target_equity == 53_000


def test_all_wins_pass_on_day_three():
    r = simulate_eval(ParametricTrades(1.0, 1000, 500), R, n_sims=200)
    assert r.pass_prob == 1.0 and set(r.days_to_pass) == {3}


def test_all_losses_bust_on_fourth_trade():
    # 50000 -> 49500 -> 49000 -> 48500; 4th trade dips to 48000 == floor -> bust
    r = simulate_eval(ParametricTrades(0.0, 1000, 500), R, n_sims=200)
    assert r.bust_prob == 1.0 and r.pass_prob == 0.0


def test_open_profit_raises_floor_and_kills_a_winning_trade():
    # closes +1000 but ran to +2500 first -> peak 52500, floor locks at 50100, equity before is 50000 <= floor
    r = simulate_eval(EmpiricalTrades([1000], mfe=[2500], mae=[0]), R, n_sims=100)
    assert r.bust_prob == 1.0
    # same closed P&L without the intratrade run passes
    ok = simulate_eval(EmpiricalTrades([1000]), R, n_sims=100)
    assert ok.pass_prob == 1.0


def test_timeouts_and_no_trading():
    r = simulate_eval(EmpiricalTrades([0.0]), ApexRules(max_days=5), n_sims=50)
    assert r.timeout_prob == 1.0
    r = simulate_eval(ParametricTrades(1.0, 1000, 500), R, p_trade_day=0.0, n_sims=50)
    assert r.timeout_prob == 1.0


def test_min_days_delays_pass():
    rules = ApexRules(min_days=5)
    r = simulate_eval(ParametricTrades(1.0, 1500, 500), rules, n_sims=50)
    assert r.pass_prob == 1.0 and set(r.days_to_pass) == {5}


def test_reproducible_and_validation():
    m = ParametricTrades(0.5, 600, 400)
    a, b = simulate_eval(m, R, n_sims=2000, seed=7), simulate_eval(m, R, n_sims=2000, seed=7)
    assert (a.passed, a.busted) == (b.passed, b.busted)
    with pytest.raises(ValueError):
        ParametricTrades(1.5, 1, 1)
    with pytest.raises(ValueError):
        simulate_eval(m, R, p_trade_day=2.0)
    with pytest.raises(ValueError):
        EmpiricalTrades([])


def _exact_pass_bust(p_win, units, rules, steps):
    """Independent exact finite-horizon DP for +-`units` trades, no intratrade excursions
    other than the trade itself (win: mfe=units; loss: mae=units)."""
    states = {(0.0, 0.0): 1.0}
    pass_p = bust_p = 0.0
    for day in range(1, steps + 1):
        nxt = {}
        for (e, pk), pr in states.items():
            for win, q in ((True, p_win), (False, 1 - p_win)):
                if q == 0:
                    continue
                pnl = units if win else -units
                mfe = units if win else 0.0
                mae = 0.0 if win else units
                pk2 = max(pk, e + mfe)
                floor = min(pk2 - rules.trailing_drawdown, rules.lock_buffer)
                if e - mae <= floor:
                    bust_p += pr * q
                    continue
                e2 = e + pnl
                if e2 >= rules.profit_target and day >= rules.min_days:
                    pass_p += pr * q
                    continue
                key = (e2, max(pk2, e2))
                nxt[key] = nxt.get(key, 0.0) + pr * q
        states = nxt
    return pass_p, bust_p


@pytest.mark.parametrize("p_win", [0.5, 0.6])
def test_matches_exact_dp(p_win):
    rules = ApexRules(start_balance=0.0, max_days=60)
    exp_pass, exp_bust = _exact_pass_bust(p_win, 1000.0, rules, 60)
    r = simulate_eval(ParametricTrades(p_win, 1000, 1000), rules, n_sims=60_000, seed=1)
    se = np.sqrt(exp_pass * (1 - exp_pass) / 60_000)
    assert abs(r.pass_prob - exp_pass) < 4 * se + 1e-9
    assert abs(r.bust_prob - exp_bust) < 4 * np.sqrt(exp_bust * (1 - exp_bust) / 60_000) + 1e-9


def test_pass_probability_increases_with_win_rate():
    df = sweep([0.4, 0.5, 0.6], [1.5], risk=350, n_sims=5000)
    assert list(df.pass_prob) == sorted(df.pass_prob) and len(df) == 3
    assert (df.pass_lo <= df.pass_prob).all() and (df.pass_prob <= df.pass_hi).all()


def test_wilson():
    lo, hi = wilson_ci(50, 100)
    assert lo < 0.5 < hi and 0.40 < lo and hi < 0.60
    assert wilson_ci(0, 0) == (0.0, 1.0)
