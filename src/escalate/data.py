"""Recorded answers of local models, and embeddings of the questions."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np

# Settings recorded by Tripwire for the same 1,500 questions. All are gemma3:4b unless noted.
SELF = ("7de72509", "27a50124", "3b4e3611", "de6449b6")  # same prompt, asked again
REWORDED = ("139527d3", "46ed1864", "573f884d", "67efa01e", "6dd94f5f", "7aa066af")
TINY = "1186ef46"  # gemma3:1b
LARGE = "4b891310"  # qwen2.5:7b
BROKEN = {"prompt overflows its window": "28e33c15", "message cut to 25 characters": "c7dc3573"}


def export(db: Path, out: Path) -> int:
    """Copy the answers this project needs out of Tripwire's store."""
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    got: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for key in (*SELF, *REWORDED, TINY, LARGE, *BROKEN.values()):
        rows = con.execute(
            "SELECT case_hash, output FROM samples WHERE fingerprint LIKE ? AND status = 'ok' "
            "ORDER BY case_hash, rep",
            (key + "%",),
        )
        for case, output in rows:
            got[case][key].append(output.strip())
    need = {*SELF, *REWORDED, TINY, LARGE}
    n = 0
    with out.open("w", encoding="utf-8") as f:
        for case in sorted(got):
            a = got[case]
            text, expected, source, tags = con.execute(
                "SELECT input, expected, source, tags FROM cases WHERE case_hash = ?", (case,)
            ).fetchone()
            again = [x for k in SELF for x in a.get(k, [])]
            if source != "banking77" or not need <= a.keys() or len(again) < 5:
                continue
            row = {
                "text": json.loads(text)["text"],
                "gold": json.loads(expected),
                "topic": next(t[7:] for t in json.loads(tags) if t.startswith("intent:")),
                "again": again[:5],
                "reworded": [a[k][0] for k in REWORDED],
                "tiny": a[TINY][0],
                "large": a[LARGE][0],
                "broken": {name: a[k][0] for name, k in BROKEN.items() if k in a},
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]


def agreement(rows: list[dict], main: list[str]) -> dict[str, np.ndarray]:
    """How far other answers back the main one. Each costs extra small-model calls."""
    return {
        "same prompt again": np.array(
            [np.mean([x == m for x in r["again"][1:]]) for r, m in zip(rows, main, strict=True)]
        ),
        "prompt reworded": np.array(
            [np.mean([x == m for x in r["reworded"]]) for r, m in zip(rows, main, strict=True)]
        ),
        "tiny model agrees": np.array(
            [float(r["tiny"] == m) for r, m in zip(rows, main, strict=True)]
        ),
        "large model agrees": np.array(
            [float(r["large"] == m) for r, m in zip(rows, main, strict=True)]
        ),
    }


OLLAMA = "http://127.0.0.1:11434"


def embed(texts: list[str], url: str = OLLAMA) -> np.ndarray:
    """Unit vectors from a local model on the CPU, so a busy graphics card does not matter."""
    out = []
    for i in range(0, len(texts), 64):
        r = httpx.post(
            f"{url}/api/embed",
            json={
                "model": "nomic-embed-text",
                "input": ["classification: " + t for t in texts[i : i + 64]],
                "options": {"num_gpu": 0},
            },
            timeout=300,
        )
        r.raise_for_status()
        out += r.json()["embeddings"]
    return np.array(out, np.float32).reshape(len(texts), -1)


class Vectors:
    """Embeddings kept on disk, so experiments run without a model server."""

    def __init__(self, path: Path, make=embed):
        self.path, self.make, self.known = path, make, {}
        if path.exists():
            with np.load(path) as z:
                self.known = dict(zip(z["keys"].tolist(), z["vectors"], strict=True))

    def __call__(self, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha256(t.encode()).hexdigest()[:20] for t in texts]
        new = {k: t for k, t in zip(keys, texts, strict=True) if k not in self.known}
        if new:
            made = self.make(list(new.values())).astype(np.float16)
            self.known.update(zip(new, made, strict=True))
            np.savez(self.path, keys=list(self.known), vectors=np.array(list(self.known.values())))
        return np.array([self.known[k] for k in keys], np.float32)


def typos(text: str, rng: np.random.Generator, rate: float = 0.12) -> str:
    """Drop, double or swap letters at this rate."""
    out, i = [], 0
    while i < len(text):
        c = text[i]
        if c.isalpha() and rng.random() < rate:
            how = rng.integers(3)
            if how == 1:
                out += [c, c]
            elif how == 2 and i + 1 < len(text):
                out += [text[i + 1], c]
                i += 1
        else:
            out.append(c)
        i += 1
    return "".join(out)
