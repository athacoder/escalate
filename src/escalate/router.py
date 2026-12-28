"""The live version: answer or pass on each question, keep a log, and watch for change."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

import numpy as np

from .certify import certify, plan
from .experiments import Task
from .monitor import ErrorMonitor, ShiftMonitor

AUDIT = 0.2  # share of kept answers a person is asked to check, chosen by chance
RELEARN = 300


class Router:
    """States: "watching" keeps what is safe; "relearning" passes everything to a person until
    RELEARN questions are labelled, then certifies a new threshold on those."""

    def __init__(self, rows: list[dict], vectors, alpha: float, log: Path | str, embed=None):
        self.alpha, self.embed = alpha, embed or vectors.make
        self.task = Task(rows, vectors)
        self.classifier = self.task.classifier
        self.lock = threading.Lock()
        self.db = sqlite3.connect(log, check_same_thread=False)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS log (id INTEGER PRIMARY KEY, at REAL, text TEXT, "
            "answer TEXT, score REAL, known REAL, kept INT, audit INT, label TEXT)"
        )
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, at REAL, after INT, "
            "what TEXT, detail TEXT)"
        )
        self._begin(*self.task.now)
        self._restore()

    def _begin(self, scores, wrong, known) -> None:
        self.rule = certify(scores, wrong, self.alpha, plan(self.task.reference, len(scores)))
        self.watch = {
            "confidence": ShiftMonitor(scores, 0.05 / 3, 0),
            "familiarity": ShiftMonitor(known, 0.05 / 3, 1),
            "checked answers": ErrorMonitor(self.alpha, 0.05 / 3),
        }
        self.state = "watching"

    def _restore(self) -> None:
        """After a restart, go through the log again so that evidence is not lost."""
        last = self.db.execute(
            "SELECT after, what, detail FROM events ORDER BY id DESC LIMIT 1"
        ).fetchone()
        since = 0
        if last:
            since, what, detail = last
            if what == "alarm":
                self.state = "relearning"
            else:
                ids = json.loads(detail)["learned_from"]
                self._begin(*self._labelled(ids))
        self.since = since
        if self.state == "watching":
            for score, known, audit, answer, label in self.db.execute(
                "SELECT score, known, audit, answer, label FROM log WHERE id > ? ORDER BY id",
                (since,),
            ).fetchall():
                self.watch["confidence"].update(score)
                self.watch["familiarity"].update(known)
                if audit and label is not None:
                    self.watch["checked answers"].update(answer != label)

    def _labelled(self, ids: list[int]):
        marks = ",".join("?" * len(ids))
        got = self.db.execute(
            f"SELECT score, answer <> label, known FROM log WHERE id IN ({marks}) ORDER BY id", ids
        ).fetchall()
        a = np.array(got, float)
        return a[:, 0], a[:, 1] > 0, a[:, 2]

    def _event(self, what: str, detail: dict) -> None:
        self.since = self.db.execute("SELECT COALESCE(MAX(id), 0) FROM log").fetchone()[0]
        self.db.execute(
            "INSERT INTO events (at, after, what, detail) VALUES (?, ?, ?, ?)",
            (time.time(), self.since, what, json.dumps(detail)),
        )

    def _alarm(self, name: str) -> None:
        self._event("alarm", {"from": name})
        self.state = "relearning"

    def route(self, text: str) -> dict:
        x = self.embed([text])
        answers, scores = self.classifier(x)
        score, known = float(scores[0]), float(self.classifier.familiar(x)[0])
        with self.lock, self.db:
            kept = self.state == "watching" and score >= self.rule.threshold
            row = self.db.execute(
                "INSERT INTO log (at, text, answer, score, known, kept, audit) "
                "VALUES (?, ?, ?, ?, ?, ?, 0) RETURNING id",
                (time.time(), text, answers[0], score, known, kept),
            ).fetchone()[0]
            # Chosen by a fixed rule on the id, so asking twice cannot change who is checked.
            audit = kept and np.random.default_rng(row).random() < AUDIT
            self.db.execute("UPDATE log SET audit = ? WHERE id = ?", (bool(audit), row))
            alarm = ""
            if self.state == "watching":
                rang = [
                    n
                    for n, v in (("confidence", score), ("familiarity", known))
                    if self.watch[n].update(v)
                ]
                if rang:
                    alarm = rang[0]
                    self._alarm(alarm)
        return {
            "id": row,
            "answer": answers[0],
            "score": round(score, 4),
            "familiarity": round(known, 4),
            "kept": bool(kept),
            "check": bool(audit),
            "alarm": alarm,
        }

    def label(self, row: int, label: str) -> dict:
        """A person says what the answer should have been."""
        with self.lock, self.db:
            got = self.db.execute(
                "SELECT answer, audit, label FROM log WHERE id = ?", (row,)
            ).fetchone()
            if got is None:
                raise KeyError(row)
            answer, audit, before = got
            if before is not None:
                raise ValueError("already labelled")
            self.db.execute("UPDATE log SET label = ? WHERE id = ?", (label, row))
            # Only answers picked by chance count. People mostly report the wrong ones.
            if self.state == "watching" and audit and row > self.since:
                if self.watch["checked answers"].update(answer != label):
                    self._alarm("checked answers")
            elif self.state == "relearning":
                ids = [
                    r[0]
                    for r in self.db.execute(
                        "SELECT id FROM log WHERE id > ? ORDER BY id LIMIT ?", (self.since, RELEARN)
                    )
                ]
                missing = self.db.execute(
                    "SELECT COUNT(*) FROM log WHERE label IS NULL AND id > ? AND id <= ?",
                    (self.since, ids[-1] if ids else 0),
                ).fetchone()[0]
                # The first RELEARN in a row, all labelled: skipping the hard ones would cheat.
                if len(ids) == RELEARN and not missing:
                    self._begin(*self._labelled(ids))
                    self._event(
                        "new threshold",
                        {"learned_from": ids, "threshold": str(self.rule.threshold)},
                    )
            return {"right": answer == label, "state": self.state}

    def status(self) -> dict:
        with self.lock:
            total, kept, labelled = self.db.execute(
                "SELECT COUNT(*), COALESCE(SUM(kept), 0), COUNT(label) FROM log"
            ).fetchone()
            fresh = self.db.execute(
                "SELECT COUNT(label) FROM log WHERE id > ?", (self.since,)
            ).fetchone()[0]
            events = self.db.execute(
                "SELECT after, what, detail FROM events ORDER BY id DESC LIMIT 20"
            ).fetchall()
        return {
            "state": self.state,
            "limit": self.alpha,
            "threshold": self.rule.threshold if self.rule.keeps else None,
            "sample": {
                "kept": self.rule.kept,
                "wrong": self.rule.wrong,
                "upper": round(self.rule.upper, 4),
            },
            "seen": total,
            "kept": kept,
            "labelled": labelled,
            "relearned": min(fresh, RELEARN) if self.state == "relearning" else None,
            "needed": RELEARN,
            "evidence": {
                k: round(float(np.log(m.evidence) / np.log(1 / m.delta)), 3)
                for k, m in self.watch.items()
            },
            "events": [
                {
                    "after": a,
                    "what": w,
                    "detail": {k: v for k, v in json.loads(d).items() if k != "learned_from"},
                }
                for a, w, d in events
            ],
        }
