"""Notice, while running, that the promise no longer holds.

Both monitors are bets that can be checked after every question. If nothing is wrong, the chance
that one EVER raises an alarm is at most delta, however long it runs and however often it is
read. A fixed-size test repeated every day has no such limit."""

from __future__ import annotations

import numpy as np


class ErrorMonitor:
    """Alarm when kept answers are wrong more often than alpha. Needs labels for some of them."""

    def __init__(self, alpha: float, delta: float = 0.05):
        self.alpha, self.delta = alpha, delta
        # Several bet sizes at once, averaged, so the size need not be tuned to the drift.
        self.bets = np.array([0.05, 0.1, 0.2, 0.4, 0.8]) / alpha
        self.logs = np.zeros(len(self.bets))
        self.seen = 0
        self.alarm = False

    @property
    def evidence(self) -> float:
        top = self.logs.max()
        return float(np.exp(top) * np.mean(np.exp(self.logs - top)))

    def update(self, wrong: bool) -> bool:
        self.seen += 1
        self.logs += np.log1p(self.bets * (float(wrong) - self.alpha))
        self.alarm = self.alarm or self.evidence >= 1 / self.delta
        return self.alarm


class ShiftMonitor:
    """Alarm when scores stop looking like the labelled sample. Needs no labels at all.

    Each new score is ranked among the sample and the scores seen so far. With no shift the ranks
    are even; a bet on low ranks grows when the small model becomes less sure."""

    def __init__(self, reference, delta: float = 0.05, seed: int = 0):
        self.sorted = np.sort(np.asarray(reference, float)).tolist()
        self.delta = delta
        self.rng = np.random.default_rng(seed)
        self.powers = np.array([0.4, 0.6, 0.8])
        self.logs = np.zeros(len(self.powers))
        self.seen = 0
        self.alarm = False

    @property
    def evidence(self) -> float:
        top = self.logs.max()
        return float(np.exp(top) * np.mean(np.exp(self.logs - top)))

    def update(self, score: float) -> bool:
        lo = np.searchsorted(self.sorted, score, "left")
        hi = np.searchsorted(self.sorted, score, "right")
        p = (lo + self.rng.random() * (hi - lo + 1)) / (len(self.sorted) + 1)
        self.sorted.insert(int(hi), float(score))
        self.seen += 1
        self.logs += np.log(self.powers) + (self.powers - 1) * np.log(max(p, 1e-12))
        self.alarm = self.alarm or self.evidence >= 1 / self.delta
        return self.alarm
