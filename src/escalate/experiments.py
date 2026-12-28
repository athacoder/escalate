"""Which answerer keeps most, is the promise kept, and is a change noticed?"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from . import data
from .certify import certify, certify_all, joint, plan, uncorrected
from .monitor import ErrorMonitor, ShiftMonitor
from .score import Classifier, Scorer

METHODS = {
    "planned order": certify,
    "all at once": certify_all,
    "picked on the sample": uncorrected,
    "wrong-and-kept bound": joint,
}
World = tuple[np.ndarray, np.ndarray, np.ndarray]  # score, wrong, familiarity of each question


class Task:
    """Questions split in two: one part trains the answerer, the other stands in for the world.

    route is "classifier" (embeddings and logistic regression, one cheap call) or "small model"
    (a 4B language model asked seven ways, a 1B model once, scored by how far they agree)."""

    def __init__(self, rows: list[dict], vectors, route: str = "classifier", seed: int = 0):
        order = np.random.default_rng(seed).permutation(len(rows))
        cut = int(len(rows) * 0.4)
        self.fit, self.world = [rows[i] for i in order[:cut]], [rows[i] for i in order[cut:]]
        self.vectors, self.route = vectors, route
        x = vectors([r["text"] for r in self.fit])
        self.classifier = Classifier(x, [r["gold"] for r in self.fit])
        self.reference = self.classifier.reference
        if route == "small model":
            answers = [r["again"][0] for r in self.fit]
            right = np.array([a == r["gold"] for a, r in zip(answers, self.fit, strict=True)])
            self.scorer = Scorer(self.agreement(self.fit), answers, right)
            self.reference = self.scorer(self.agreement(self.fit), answers)
        self.now = self.view(self.world)
        self.scores, self.wrong, self.known = self.now

    @staticmethod
    def agreement(rows: list[dict]) -> np.ndarray:
        found = data.agreement(rows, [r["again"][0] for r in rows])
        return np.column_stack([found["prompt reworded"], found["tiny model agrees"]])

    def answer(self, rows: list[dict], change=None) -> tuple[list[str], np.ndarray, np.ndarray]:
        x = self.vectors([change(r["text"]) if change else r["text"] for r in rows])
        if self.route == "small model":
            answers = [r["again"][0] for r in rows]
            scores = self.scorer(self.agreement(rows), answers)
        else:
            answers, scores = self.classifier(x)
        return answers, scores, self.classifier.familiar(x)

    def view(self, rows: list[dict], change=None) -> World:
        answers, scores, known = self.answer(rows, change)
        return scores, np.array([a != r["gold"] for a, r in zip(answers, rows, strict=True)]), known


def answerers(rows: list[dict], vectors) -> list[dict]:
    """How often each answerer is right on the same questions, and how well its score sorts them."""
    out = []
    for route in ("classifier", "small model"):
        t = Task(rows, vectors, route)
        out.append({"name": route, "right": round(float(1 - t.wrong.mean()), 3),
                    "auc": round(float(roc_auc_score(~t.wrong, t.scores)), 3)})  # fmt: skip
    large = np.mean([r["large"] == r["gold"] for r in t.world])
    return [*out, {"name": "large model", "right": round(float(large), 3), "auc": None}]


def signals(rows: list[dict]) -> list[dict]:
    """How well agreement between language models tells right answers from wrong ones."""
    answers = [r["again"][0] for r in rows]
    right = np.array([a == r["gold"] for a, r in zip(answers, rows, strict=True)])
    out = []
    for name, s in data.agreement(rows, answers).items():
        full = s == 1
        out.append({"name": name, "auc": round(float(roc_auc_score(right, s)), 3),
                    "agrees": round(float(full.mean()), 3),
                    "right_when_agrees": round(float(right[full].mean()), 3)})  # fmt: skip
    return out


def promise(task: Task, alphas, labelled: int, runs: int = 400, methods=METHODS) -> list[dict]:
    """Draw many labelled samples from the world and count how often the promise is broken.

    The world is finite and known, so the true error of a threshold is exact here."""
    scores, wrong, order, out = task.scores, task.wrong, plan(task.reference, labelled), []
    for alpha in alphas:
        for name, method in methods.items():
            rng = np.random.default_rng(0)
            broken, kept = 0, []
            for _ in range(runs):
                i = rng.integers(0, len(scores), labelled)
                rule = method(scores[i], wrong[i], alpha, order)
                keep = scores >= rule.threshold
                kept.append(keep.mean())
                broken += bool(keep.any() and wrong[keep].mean() > alpha)
            out.append({"alpha": alpha, "method": name, "broken": broken / runs,
                        "kept": round(float(np.mean(kept)), 4)})  # fmt: skip
    return out


WATCH = ("scores", "questions", "errors")


def stream(task: Task, after: World | None, alpha: float, *, start: int = 500, steps: int = 2000,
           labelled: int = 400, audit: float = 0.2, relearn: int = 300, seed: int = 0,
           watch: tuple[str, ...] = WATCH) -> dict:  # fmt: skip
    """Run the router question by question; from `start` on, questions come from `after`.

    When an alarm sounds every question is escalated. Whoever answers those supplies labels, and
    after `relearn` of them a fresh threshold is certified. All monitors share one 5% budget."""
    rng = np.random.default_rng(seed)
    share = 0.05 / max(1, len(watch))

    def begin(scores, wrong, known):
        rule = certify(scores, wrong, alpha, plan(task.reference, len(scores)))
        return rule, {
            "scores": ShiftMonitor(scores, share, seed),
            "questions": ShiftMonitor(known, share, seed + 1),
            "errors": ErrorMonitor(alpha, share),
        }

    i = rng.integers(0, len(task.scores), labelled)
    rule, monitors = begin(*(x[i] for x in task.now))
    kept, bad, alarms, fresh = np.zeros(steps, bool), np.zeros(steps, bool), [], None
    for t in range(steps):
        world = task.now if t < start or after is None else after
        j = rng.integers(0, len(world[0]))
        score, wrong, known = (x[j] for x in world)
        if fresh is not None:
            fresh.append((score, wrong, known))
            if len(fresh) == relearn:
                got = np.array(fresh, float)
                rule, monitors = begin(got[:, 0], got[:, 1] > 0, got[:, 2])
                fresh = None
            continue
        kept[t] = score >= rule.threshold
        bad[t] = kept[t] and wrong
        rang = [
            name
            for name, value in (("scores", score), ("questions", known))
            if name in watch and monitors[name].update(value)
        ]
        audited = kept[t] and rng.random() < audit
        if audited and "errors" in watch and monitors["errors"].update(bool(wrong)):
            rang.append("errors")
        if rang:
            alarms.append((t, rang[0]))
            fresh = []
    return {"kept": kept, "bad": bad, "alarms": alarms}


POLICIES = {
    "no monitor": (),
    "checked answers only": ("errors",),
    "confidence only": ("scores",),
    "familiarity only": ("questions",),
    "all three": WATCH,
}


def shift(task: Task, after, alpha: float, watch, runs: int, start: int = 500) -> dict:
    got = [stream(task, after, alpha, seed=r, watch=watch, start=start) for r in range(runs)]
    first = [next((a for a in g["alarms"] if a[0] >= start), None) for g in got]
    seen = [a[0] - start for a in first if a]

    def rate(part: slice) -> float | None:
        kept = sum(int(g["kept"][part].sum()) for g in got)
        return round(sum(int(g["bad"][part].sum()) for g in got) / kept, 4) if kept else None

    return {
        "error_before": rate(slice(0, start)),
        "error_after": rate(slice(start, None)),
        "kept_after": round(float(np.mean([g["kept"][start:].mean() for g in got])), 3),
        "wrong_sent": round(float(np.mean([g["bad"][start:].sum() for g in got])), 1),
        "false_alarms": float(np.mean([any(t < start for t, _ in g["alarms"]) for g in got])),
        "noticed": len(seen) / runs,
        "delay": float(np.median(seen)) if seen else None,
        "rang_first": {w: sum(a[1] == w for a in first if a) for w in WATCH},
    }


def changes(rows: list[dict], vectors) -> dict[str, tuple[Task, World | None]]:
    """What may happen to the questions after the threshold is set."""
    task = Task(rows, vectors)
    topics = sorted({r["gold"] for r in rows})
    new = set(np.random.default_rng(1).choice(topics, 20, replace=False).tolist())
    old = Task([r for r in rows if r["gold"] not in new], vectors)
    unseen = old.view([r for r in rows if r["gold"] in new])
    rng = np.random.default_rng(2)
    # 30% of messages are about something new: repeat each part so that a plain draw gives that.
    pick_old = rng.integers(0, len(old.scores), 7000)
    pick_new = rng.integers(0, len(unseen[0]), 3000)
    mixed = tuple(
        np.concatenate([a[pick_old], b[pick_new]]) for a, b in zip(old.now, unseen, strict=True)
    )
    return {
        "nothing changes": (task, None),
        "30% of messages are on new topics": (old, mixed),
        "every message has typos": (task, task.view(task.world, lambda s: data.typos(s, rng))),
        "messages are cut to 25 characters": (task, task.view(task.world, lambda s: s[:25])),
    }
