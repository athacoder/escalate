import numpy as np
import pytest

from escalate.certify import (
    certify,
    certify_all,
    grid,
    joint,
    plan,
    sample_size,
    uncorrected,
    upper_bound,
)  # fmt: skip

LEVELS = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
ERROR = np.array([0.7, 0.5, 0.3, 0.12, 0.09])  # true error at each score level
SHARE = np.array([0.1, 0.15, 0.2, 0.25, 0.3])


def world(rng, n):
    i = rng.choice(5, n, p=SHARE)
    return LEVELS[i], rng.random(n) < ERROR[i]


def true_error(threshold):
    keep = LEVELS >= threshold
    return 0.0 if not keep.any() else float((SHARE * ERROR)[keep].sum() / SHARE[keep].sum())


PRIOR = np.random.default_rng(9).choice(LEVELS, 500, p=SHARE)  # scores from an earlier sample


def broken(method, alpha, runs=1500, n=300, order=None):
    rng = np.random.default_rng(1)
    order = plan(PRIOR, n) if order is None else order
    got = [method(*world(rng, n), alpha, order).threshold for _ in range(runs)]
    return np.mean([true_error(t) > alpha for t in got])


LIMIT = 0.05 + 3 * (0.05 * 0.95 / 1500) ** 0.5


@pytest.mark.parametrize("method", [certify, certify_all])
@pytest.mark.parametrize("alpha", [0.1, 0.155, 0.2, 0.3])
def test_promise_is_kept(alpha, method):
    # 0.1 and 0.155 sit just under the true error of a threshold, where cheating pays most.
    assert broken(method, alpha) <= LIMIT


@pytest.mark.parametrize("order", [LEVELS, LEVELS[::-1], LEVELS[[2, 0, 4, 1, 3]]])
def test_a_bad_plan_costs_keeping_but_never_the_promise(order):
    assert broken(certify, 0.155, order=order) <= LIMIT


def test_the_usual_shortcuts_break_it():
    # Keeping scores of 0.8 and up is truly wrong 10.36% of the time, just over a 10% target.
    assert broken(uncorrected, 0.1) > 0.3
    assert broken(joint, 0.1) > 0.9


def test_enough_data_keeps_what_is_safe():
    s, w = world(np.random.default_rng(2), 20_000)
    assert certify(s, w, 0.15, plan(PRIOR, 20_000)).threshold == 0.8
    assert not certify(s, w, 0.05, plan(PRIOR, 20_000)).keeps


def test_exact_bound_matches_known_values():
    assert upper_bound(0, 59, 0.05) == pytest.approx(1 - 0.05 ** (1 / 59))
    assert upper_bound(0, 0, 0.05) == 1.0 and upper_bound(3, 3, 0.05) == 1.0
    assert upper_bound(5, 100, 0.05) == pytest.approx(0.1023, abs=5e-4)


def test_grid_is_small_and_strictest_first():
    g = grid(np.random.default_rng(3).random(999))
    assert len(g) == 12 and (np.diff(g) < 0).all()


def test_nothing_to_learn_from():
    order = plan(PRIOR, 10)
    assert not certify([], [], 0.1, order).keeps
    assert not certify([1.0] * 10, [False] * 10, 0.1, order).keeps  # too few to promise anything


def test_sample_size_delivers_its_power():
    n = sample_size(0.05, 0.1)
    rng = np.random.default_rng(4)
    ok = np.mean([upper_bound(rng.binomial(n, 0.05), n, 0.05) <= 0.1 for _ in range(3000)])
    assert 0.77 <= ok <= 0.9
