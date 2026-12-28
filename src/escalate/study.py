"""Run every experiment and write what the README and the website show."""

from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import data
from .certify import certify, plan
from .experiments import (
    METHODS,
    POLICIES,
    Task,
    answerers,
    changes,
    promise,
    shift,
    signals,
    stream,
)

LIMITS = [round(a / 100, 2) for a in range(3, 21)]
SAMPLES = (100, 200, 400, 800)
ALPHA, LABELLED = 0.1, 400


def _load(folder: str) -> tuple[list[dict], data.Vectors]:
    root = Path(folder)
    return data.load(root / "banking77.jsonl"), data.Vectors(root / "vectors.npz")


def _dial(job) -> list[dict]:
    folder, labelled, runs = job
    task = Task(*_load(folder))
    order = plan(task.reference, labelled)
    pick = np.random.default_rng(0).integers(0, len(task.scores), labelled)
    out = []
    for row in promise(task, LIMITS, labelled, runs, {"planned order": certify}):
        rule = certify(task.scores[pick], task.wrong[pick], row["alpha"], order)
        out.append({"limit": row["alpha"], "labelled": labelled, "kept": row["kept"],
                    "broken": row["broken"],
                    "example": {"threshold": rule.threshold if rule.keeps else None,
                                "kept": rule.kept, "wrong": rule.wrong,
                                "upper": round(rule.upper, 4)}})  # fmt: skip
    return out


def _methods(job) -> list[dict]:
    folder, route, limits, runs = job
    task = Task(*_load(folder), route)
    return [{"route": route, **r} for r in promise(task, limits, LABELLED, runs, METHODS)]


def _change(job) -> dict:
    folder, name, policy, runs = job
    task, world = changes(*_load(folder))[name]
    return {"change": name, "policy": policy, "runs": runs,
            **shift(task, world, ALPHA, POLICIES[policy], runs)}  # fmt: skip


def _replay(job) -> dict:
    """One run in full, for the website: what happened to each message."""
    folder, name = job
    task, world = changes(*_load(folder))[name]
    out = {"change": name}
    for policy in ("no monitor", "all three"):
        g = stream(task, world, ALPHA, seed=1, watch=POLICIES[policy])
        # 0 passed to a person, 1 kept and right, 2 kept and wrong
        out[policy] = {"what": "".join(map(str, (g["kept"] * 1 + g["bad"] * 1).tolist())),
                       "alarms": g["alarms"]}  # fmt: skip
    return out


def run(folder: Path, out: Path, runs: int = 400, workers: int = 6) -> dict:
    began = time.time()
    rows, vectors = _load(str(folder))
    changes(rows, vectors)  # embeds every changed question once, before the workers need them
    root = str(folder)
    task = Task(rows, vectors)
    names = list(changes(rows, vectors))
    answers, scores, _ = task.answer(task.world)
    with ProcessPoolExecutor(workers) as pool:
        dial = pool.map(_dial, [(root, n, runs) for n in SAMPLES])
        methods = pool.map(_methods, [
            (root, "classifier", (0.05, 0.1, 0.15), runs),
            (root, "small model", (0.2, 0.25, 0.3), runs),
        ])  # fmt: skip
        change = pool.map(_change, [(root, n, p, runs // 8) for n in names for p in POLICIES])
        replay = pool.map(_replay, [(root, n) for n in names])
        result = {
            "questions": {"all": len(rows), "trained_on": len(task.fit), "world": len(task.world),
                          "answers": len({r["gold"] for r in rows})},
            "limit": ALPHA, "labelled": LABELLED, "runs": runs,
            "answerers": answerers(rows, vectors),
            "signals": signals(rows),
            "dial": [r for part in dial for r in part],
            "methods": [r for part in methods for r in part],
            "changes": list(change),
            "replays": list(replay),
            "world": sorted(
                ([round(float(s), 4), r["text"], a, r["gold"]]
                 for s, r, a in zip(scores, task.world, answers, strict=True)),
                key=lambda x: -x[0],
            ),
        }  # fmt: skip
    result["seconds"] = round(time.time() - began)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    return result
