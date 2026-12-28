"""Give an answer, and one number for how likely that answer is right."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold


class Reliability:
    """How often each answer has been right before. Some labels are simply given too freely."""

    def __init__(self, answers: list[str], right: np.ndarray, weight: float = 4.0):
        self.base, self.weight = float(np.mean(right)), weight
        self.seen: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
        for a, r in zip(answers, right, strict=True):
            self.seen[a][0] += 1
            self.seen[a][1] += r

    def __call__(self, answers: list[str], leave_out: np.ndarray | None = None) -> np.ndarray:
        """leave_out removes each row's own label, so a fit on these rows is not fooled by it."""
        out = []
        for i, a in enumerate(answers):
            n, k = self.seen.get(a, (0.0, 0.0))
            if leave_out is not None:
                n, k = n - 1, k - leave_out[i]
            out.append((k + self.weight * self.base) / (n + self.weight))
        return np.array(out)


class Scorer:
    """Logistic regression over the evidence, fitted on labelled questions."""

    def __init__(self, evidence: np.ndarray, answers: list[str], right: np.ndarray):
        self.reliability = Reliability(answers, right)
        x = np.column_stack([evidence, self.reliability(answers, right)])
        self.mean, self.std = x.mean(0), x.std(0) + 1e-9
        self.model = LogisticRegression().fit((x - self.mean) / self.std, right)

    def __call__(self, evidence: np.ndarray, answers: list[str]) -> np.ndarray:
        x = np.column_stack([evidence, self.reliability(answers)])
        return self.model.predict_proba((x - self.mean) / self.std)[:, 1]


def _model() -> LogisticRegression:
    return LogisticRegression(alpha=1 / 30, max_iter=2000)


def _top(model: LogisticRegression, x: np.ndarray) -> tuple[list[str], np.ndarray]:
    p = np.clip(model.predict_proba(x), 1e-9, 1 - 1e-9)
    best = p.max(1)
    return model.classes_[p.argmax(1)].tolist(), np.log(best / (1 - best))


class Classifier:
    """A plain classifier on question embeddings, with a score for each of its answers."""

    def __init__(self, x: np.ndarray, gold: list[str], folds: int = 3):
        labels = np.array(gold)
        self.known = x
        self.model = _model().fit(x, labels)
        # Its confidence on questions it was trained on is too high, so score held-out folds.
        answers, sure = np.empty(len(x), object), np.empty(len(x))
        for a, b in KFold(folds, shuffle=True, random_state=0).split(x):
            answers[b], sure[b] = _top(_model().fit(x[a], labels[a]), x[b])
        right = answers == labels
        self.scorer = Scorer(sure[:, None], answers.tolist(), right)
        self.reference = self.scorer(sure[:, None], answers.tolist())

    def __call__(self, x: np.ndarray) -> tuple[list[str], np.ndarray]:
        answers, sure = _top(self.model, x)
        return answers, self.scorer(sure[:, None], answers)

    def familiar(self, x: np.ndarray) -> np.ndarray:
        """Closeness to the nearest question it was trained on."""
        return (x @ self.known.T).max(1)
