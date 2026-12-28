from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from escalate import router as router_module
from escalate.data import Vectors, typos
from escalate.experiments import Task
from escalate.router import Router
from escalate.server import create

RNG = np.random.default_rng(0)
TOPICS = RNG.normal(size=(5, 16))  # topics 0 to 3 are known, 4 is new


def draw(topic, rng, spread=1.4):
    v = TOPICS[topic] + spread * rng.normal(size=16)
    return v / np.linalg.norm(v)


def fake_embed(texts):
    """A text is "topic:number", so its vector is known without a model."""
    out = [draw(int(t[0]), np.random.default_rng(int(t[2:]))) for t in texts]
    return np.array(out, np.float32).reshape(len(texts), 16)


ROWS = [{"text": f"{i % 4}:{i}", "gold": f"t{i % 4}"} for i in range(800)]


@pytest.fixture
def make(tmp_path):
    def build(log=":memory:"):
        return Router(ROWS, Vectors(tmp_path / "v.npz", fake_embed), 0.1, log)

    return build


def gold(text):
    return f"t{text[0]}"


def test_keeps_sure_answers_and_passes_unsure_ones(make):
    r = make()
    got = [r.route(f"{i % 4}:{i + 5000}") for i in range(300)]
    kept = [g for g in got if g["kept"]]
    assert 100 < len(kept) and r.state == "watching"
    assert all((g["score"] >= r.rule.threshold) == g["kept"] for g in got)
    assert 0.1 < np.mean([g["check"] for g in kept]) < 0.32
    assert not any(g["check"] for g in got if not g["kept"])


def test_new_topic_rings_then_labels_bring_it_back(make, monkeypatch):
    monkeypatch.setattr(router_module, "RELEARN", 120)
    r, n = make(), 0
    while r.state == "watching":
        got = r.route(f"{4 if n % 2 else n % 4}:{n + 9000}")
        n += 1
        assert n < 500
    assert got["alarm"] in ("familiarity", "confidence")
    after = [r.route(f"{i % 4}:{i + 20000}") for i in range(120)]
    assert not any(g["kept"] for g in after)
    for i, g in enumerate(after[1:], 1):
        r.label(g["id"], gold(f"{i % 4}:"))
    assert r.state == "relearning"  # one question in the row still has no label
    assert r.label(after[0]["id"], "t0")["state"] == "watching"
    assert [e["what"] for e in r.status()["events"]] == ["new threshold", "alarm"]
    assert any(r.route(f"{i % 4}:{i + 30000}")["kept"] for i in range(50))


def test_only_answers_picked_by_chance_count_as_evidence(make):
    r = make()
    got = [r.route(f"{i % 4}:{i + 5000}") for i in range(200)]
    for g in got:
        if g["kept"] and not g["check"]:
            r.label(g["id"], "t9")  # a flood of complaints
    assert r.watch["checked answers"].seen == 0 and r.state == "watching"
    for g in got:
        if g["check"]:
            r.label(g["id"], "t9")
    assert r.state == "relearning"


@pytest.mark.parametrize("ring", [False, True])
def test_a_restart_forgets_nothing(make, tmp_path, ring):
    r = make(tmp_path / "log.db")
    for i in range(400 if ring else 60):
        g = r.route(f"{4 if ring and i % 2 else i % 4}:{i + 7000}")
        if g["check"]:
            r.label(g["id"], gold(f"{i % 4}:"))
    again = make(tmp_path / "log.db")
    assert again.state == r.state == ("relearning" if ring else "watching")
    if not ring:
        for name, m in r.watch.items():
            assert again.watch[name].seen == m.seen
            assert np.isclose(again.watch[name].evidence, m.evidence, rtol=1e-6), name


def test_web_api(make):
    r = make()
    web = TestClient(create(r))
    got = web.post("/api/route", json={"text": "1:77"}).json()
    assert got["answer"] in r.classifier.model.classes_
    assert web.post("/api/label", json={"id": got["id"], "label": "nonsense"}).status_code == 422
    assert web.post("/api/label", json={"id": 999, "label": "t1"}).status_code == 404
    assert web.post("/api/label", json={"id": got["id"], "label": got["answer"]}).json()["right"]
    assert web.post("/api/label", json={"id": got["id"], "label": "t1"}).status_code == 409
    assert web.post("/api/route", json={"text": ""}).status_code == 422
    assert web.get("/api/status").json()["seen"] == 1


def test_training_scores_are_not_flattering(tmp_path):
    """Scores of questions it was trained on must predict its error on questions it was not."""
    t = Task(ROWS, Vectors(tmp_path / "v.npz", fake_embed))
    assert abs(t.reference.mean() - (1 - t.wrong.mean())) < 0.08


def test_vectors_are_made_once(tmp_path):
    calls = []

    def count(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    a = Vectors(tmp_path / "v.npz", count)(["1:1", "2:2", "1:1"])
    b = Vectors(tmp_path / "v.npz", count)(["2:2", "1:1"])
    assert calls == [2] and np.allclose(a[1], b[0]) and np.allclose(a[0], a[2])


def test_typos_change_some_letters_only():
    text = "I would like to change the name on my account 1234"
    got = typos(text, np.random.default_rng(0))
    assert got != text and "1234" in got and abs(len(got) - len(text)) < 10
    assert typos(text, np.random.default_rng(0), 0) == text


def test_recorded_answers_are_complete():
    path = Path("data/banking77.jsonl")
    if not path.exists():
        pytest.skip("no recorded answers")
    from escalate.data import load

    rows = load(path)
    assert len(rows) == 1499 and all(len(r["again"]) == 5 and len(r["reworded"]) == 6 for r in rows)
