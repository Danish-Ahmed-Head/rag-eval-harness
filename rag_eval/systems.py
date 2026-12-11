"""Systems under test. Both wrap the unmodified MiniRAG core."""
from __future__ import annotations

import time
from pathlib import Path

from system_under_test.rag import MiniRAG

DOCS = Path(__file__).resolve().parent.parent / "data" / "docs"


def build_rag() -> MiniRAG:
    rag = MiniRAG()
    for f in sorted(DOCS.glob("*.txt")):
        rag.add_path(f)
    rag.index()
    return rag


class Extractive:
    """MiniRAG as shipped, extractive mode, top-3 retrieval. No refusal threshold."""

    name = "baseline"

    def __init__(self, rag: MiniRAG, k: int = 3):
        self.rag, self.k = rag, k

    def top_score(self, question: str) -> float:
        hits = self.rag.retrieve(question, self.k)
        return hits[0][1] if hits else 0.0

    def ask(self, question: str) -> dict:
        t0 = time.perf_counter()
        hits = self.rag.retrieve(question, self.k)
        cites = [{"source": p.source, "score": round(s, 4), "text": p.text} for p, s in hits]
        ms = (time.perf_counter() - t0) * 1000
        return {"citations": cites, "latency_ms": ms}


class WithThreshold(Extractive):
    """Same system plus one rule: if the best cosine score is below min_score, refuse."""

    def __init__(self, rag: MiniRAG, min_score: float, k: int = 3):
        super().__init__(rag, k)
        self.min_score = min_score
        self.name = f"threshold_{min_score:g}"

    def ask(self, question: str) -> dict:
        res = super().ask(question)
        if not res["citations"] or res["citations"][0]["score"] < self.min_score:
            res["citations"] = []
        return res
