"""Choose how sure the small model must be before its answer is kept.

The promise: with probability at least 1 - delta over the labelled sample, no more than alpha of
the kept answers are wrong. That is the error among kept answers. A bound on "wrong and kept" out
of all questions is weaker, because keeping very few questions satisfies it for free."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import beta, binom


@dataclass(frozen=True)
class Rule:
    threshold: float  # keep an answer when its score is at least this; inf keeps nothing
    kept: int
    wrong: int
    upper: float  # upper bound on the error of kept answers

    @property
    def keeps(self) -> bool:
        return np.isfinite(self.threshold)


NOTHING = Rule(float("inf"), 0, 0, 0.0)


def upper_bound(wrong: int, n: int, delta: float) -> float:
    """Exact (Clopper-Pearson) one-sided upper bound on an error rate."""
    return 1.0 if n == 0 or wrong >= n else float(beta.ppf(1 - delta, wrong + 1, n - wrong))


def grid(reference, most: int = 12) -> np.ndarray:
    """At most `most` thresholds, strictest first, from scores that are not the labelled sample."""
    values = np.unique(np.asarray(reference, float))
    if len(values) > most:
        values = np.unique(np.quantile(reference, np.linspace(0, 0.95, most), method="nearest"))
    return values[::-1]


def plan(reference, labelled: int, delta: float = 0.05, most: int = 12) -> np.ndarray:
    """The order in which to test thresholds, easiest first.

    Scores are chances of being right, so they predict the error of each threshold. The order may
    use the reference scores and the sample size, and nothing from the labelled sample itself.
    That is what lets every test run at the full delta."""
    reference = np.asarray(reference, float)
    order = []
    for t in grid(reference, most):
        keep = reference >= t
        n = max(1, round(keep.mean() * labelled))
        order.append((upper_bound(round(n * float(1 - reference[keep].mean())), n, delta), t))
    return np.array([t for _, t in sorted(order)])


def _rule(scores, wrong, t: float, delta: float) -> Rule:
    keep = scores >= t
    n, w = int(keep.sum()), int(wrong[keep].sum())
    return Rule(float(t), n, w, upper_bound(w, n, delta))


def _loosest(passed: list[Rule]) -> Rule:
    return max(passed, key=lambda r: r.kept, default=NOTHING)


def certify(scores, wrong, alpha: float, order, delta: float = 0.05) -> Rule:
    """Test thresholds in the planned order, stop at the first that fails, keep the loosest."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, bool)
    passed = []
    for t in order:
        r = _rule(scores, wrong, t, delta)
        if r.upper > alpha:
            break
        passed.append(r)
    return _loosest(passed)


def certify_all(scores, wrong, alpha: float, order, delta: float = 0.05) -> Rule:
    """The simpler way: test every threshold and divide delta among them."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, bool)
    tested = [_rule(scores, wrong, t, delta / len(order)) for t in order]
    return _loosest([r for r in tested if r.upper <= alpha])


def uncorrected(scores, wrong, alpha: float, order) -> Rule:
    """The common shortcut: take the loosest threshold that looked good on the sample."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, bool)
    tested = [_rule(scores, wrong, t, 0.5) for t in order]
    return _loosest([r for r in tested if r.kept and r.wrong / r.kept <= alpha])


def joint(scores, wrong, alpha: float, order) -> Rule:
    """Conformal risk control on "wrong and kept" out of all questions."""
    scores, wrong = np.asarray(scores, float), np.asarray(wrong, bool)
    passed = []
    for t in sorted(order, reverse=True):
        r = _rule(scores, wrong, t, 0.5)
        if (r.wrong + 1) / (len(scores) + 1) > alpha:
            break  # the loss only grows as the threshold loosens
        passed.append(r)
    return _loosest(passed)


def sample_size(true_error: float, alpha: float, delta: float = 0.05, power: float = 0.8) -> int:
    """Kept, labelled answers needed for the bound to pass with the given chance."""
    n = 5
    while n < 200_000:
        most = int(binom.ppf(delta, n, alpha))
        while most >= 0 and upper_bound(most, n, delta) > alpha:
            most -= 1
        if most >= 0 and binom.cdf(most, n, true_error) >= power:
            return n
        n = max(n + 1, int(n * 1.03))
    raise ValueError("the true error is too close to the target")
