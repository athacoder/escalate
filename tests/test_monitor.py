import numpy as np
import pytest

from escalate.monitor import ErrorMonitor, ShiftMonitor


def ever(make, draw, runs, steps):
    """Share of runs with an alarm at any point, and the median step of the alarm."""
    at = []
    for r in range(runs):
        rng = np.random.default_rng(r)
        m = make(rng)
        at.append(next((i for i, x in enumerate(draw(rng, steps)) if m.update(x)), None))
    hit = [a for a in at if a is not None]
    return len(hit) / runs, (np.median(hit) if hit else None)


def test_error_monitor_stays_quiet_at_exactly_the_limit():
    rate, _ = ever(lambda _: ErrorMonitor(0.1), lambda g, n: g.random(n) < 0.1, 400, 2000)
    assert rate <= 0.05 + 3 * (0.05 * 0.95 / 400) ** 0.5


@pytest.mark.parametrize("error, within", [(0.2, 200), (0.4, 40)])
def test_error_monitor_catches_a_real_rise(error, within):
    rate, step = ever(lambda _: ErrorMonitor(0.1), lambda g, n: g.random(n) < error, 200, 2000)
    assert rate == 1 and step <= within


def test_a_daily_fixed_test_does_cry_wolf():
    """The reason for the betting form: checking an ordinary test repeatedly adds up."""
    from scipy.stats import binom

    alarms = 0
    for r in range(200):
        wrong = np.cumsum(np.random.default_rng(r).random(2000) < 0.1)
        alarms += any(binom.sf(wrong[n - 1] - 1, n, 0.1) < 0.05 for n in range(50, 2001, 50))
    assert alarms / 200 > 0.15


def sample(g, n, p=(0.1, 0.2, 0.7)):
    return g.choice([0.6, 0.8, 1.0], n, p=p)


def test_shift_monitor_stays_quiet_without_a_shift():
    rate, _ = ever(lambda g: ShiftMonitor(sample(g, 300), seed=1), sample, 300, 800)
    assert rate <= 0.05 + 3 * (0.05 * 0.95 / 300) ** 0.5


def test_shift_monitor_sees_falling_confidence_without_labels():
    rate, step = ever(
        lambda g: ShiftMonitor(sample(g, 300)),
        lambda g, n: sample(g, n, (0.35, 0.3, 0.35)), 100, 800,
    )  # fmt: skip
    assert rate > 0.95 and step < 120
