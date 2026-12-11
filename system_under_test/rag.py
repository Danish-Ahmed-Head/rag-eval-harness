# Vendored copy of MiniRAG rag.py (my own code, MIT) from github.com/Danish-Ahmed-Head/minirag-demo.
# Copied unchanged so this harness runs with no install. The system under test is NOT modified.
"""MiniRAG — a small, honest, runnable RAG core (pure standard library).

Retrieval is keyless and dependency-free: a TF-IDF vector store with cosine
similarity, in plain Python. No numpy, no model download, no API key — it runs on
any machine, which is the whole point of a public demo. For production you swap the
vectorizer for real embeddings + FAISS (exactly what Blink does); the interface
below is the seam.

Answering is extractive by default (returns the top passages with citations, so
nothing is hallucinated). If an LLM key is present it synthesises a natural-language
answer *grounded in those passages* — and self-disables cleanly when no key is set,
the same pattern the agent-core lead engine uses.

CLI:  python rag.py            # ingests sample_docs/, then Q&A in the terminal
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def _chunk(text: str, size: int = 60, overlap: int = 15) -> list[str]:
    """Split into overlapping ~size-word chunks — different corpora want different
    sizes; this is the knob you'd tune per document type (Blink's lesson)."""
    words = text.split()
    if len(words) <= size:
        return [text.strip()] if text.strip() else []
    out, i = [], 0
    while i < len(words):
        out.append(" ".join(words[i:i + size]))
        i += size - overlap
    return out


@dataclass
class Passage:
    source: str
    text: str


@dataclass
class MiniRAG:
    passages: list[Passage] = field(default_factory=list)
    _idf: dict[str, float] = field(default_factory=dict)
    _vecs: list[dict[str, float]] = field(default_factory=list)  # L2-normalised tf-idf

    # --- ingest -----------------------------------------------------------
    def add(self, text: str, source: str) -> int:
        chunks = _chunk(text)
        for c in chunks:
            self.passages.append(Passage(source=source, text=c))
        return len(chunks)

    def add_path(self, path: str | Path) -> int:
        p = Path(path)
        return self.add(p.read_text(encoding="utf-8", errors="ignore"), source=p.name)

    def index(self) -> None:
        """Build TF-IDF vectors. Call after adding documents."""
        docs_tokens = [_tokenize(p.text) for p in self.passages]
        n = len(self.passages)
        df: dict[str, int] = {}
        for toks in docs_tokens:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        self._idf = {t: math.log((1 + n) / (1 + c)) + 1.0 for t, c in df.items()}
        self._vecs = [self._vec(toks) for toks in docs_tokens]

    def _vec(self, toks: list[str]) -> dict[str, float]:
        if not toks:
            return {}
        tf: dict[str, float] = {}
        for t in toks:
            tf[t] = tf.get(t, 0.0) + 1.0
        vec = {t: (c / len(toks)) * self._idf.get(t, 0.0) for t, c in tf.items()}
        norm = math.sqrt(sum(w * w for w in vec.values()))
        if norm:
            for t in vec:
                vec[t] /= norm
    # NB: unknown query terms (idf 0.0) drop out — expected for TF-IDF.
        return vec

    # --- retrieve ---------------------------------------------------------
    def retrieve(self, query: str, k: int = 3) -> list[tuple[Passage, float]]:
        if not self._vecs:
            raise RuntimeError("call index() after adding documents")
        qv = self._vec(_tokenize(query))
        scored: list[tuple[int, float]] = []
        for i, dv in enumerate(self._vecs):
            small, big = (qv, dv) if len(qv) < len(dv) else (dv, qv)
            s = sum(w * big.get(t, 0.0) for t, w in small.items())  # cosine (both unit-norm)
            if s > 0:
                scored.append((i, s))
        scored.sort(key=lambda x: -x[1])
        return [(self.passages[i], float(s)) for i, s in scored[:k]]

    # --- answer -----------------------------------------------------------
    def answer(self, query: str, k: int = 3) -> dict:
        hits = self.retrieve(query, k)
        if not hits:
            return {"answer": "No relevant passage found in the indexed documents.",
                    "citations": [], "grounded": True, "mode": "none"}
        citations = [{"source": p.source, "score": round(s, 3), "text": p.text} for p, s in hits]
        llm = _llm_answer(query, citations)
        if llm:
            return {"answer": llm, "citations": citations, "grounded": True, "mode": "llm"}
        top = citations[0]  # extractive — no key, no hallucination: quote the top passage
        return {"answer": f"(extractive — set an LLM key for synthesis) {top['text']}",
                "citations": citations, "grounded": True, "mode": "extractive"}


def _llm_answer(query: str, citations: list[dict]) -> str | None:
    """Optional grounded synthesis via OpenAI-compatible or Anthropic API. Returns
    None (self-disables) when no key is set — retrieval still works without it."""
    context = "\n\n".join(f"[{c['source']}] {c['text']}" for c in citations)
    prompt = (f"Answer the question using ONLY the sources below. Cite the [source] "
              f"you used. If they don't contain the answer, say so.\n\n"
              f"Sources:\n{context}\n\nQuestion: {query}\nAnswer:")
    key = os.environ.get("OPENAI_API_KEY")
    if key:
        try:
            import httpx
            r = httpx.post("https://api.openai.com/v1/chat/completions",
                           headers={"Authorization": f"Bearer {key}"},
                           json={"model": os.environ.get("RAG_MODEL", "gpt-4o-mini"),
                                 "messages": [{"role": "user", "content": prompt}],
                                 "temperature": 0}, timeout=30)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            return None
    key = os.environ.get("ANTHROPIC_API_KEY")
    if key:
        try:
            import httpx
            r = httpx.post("https://api.anthropic.com/v1/messages",
                           headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
                           json={"model": os.environ.get("RAG_MODEL", "claude-3-5-haiku-20241022"),
                                 "max_tokens": 400,
                                 "messages": [{"role": "user", "content": prompt}]}, timeout=30)
            r.raise_for_status()
            return r.json()["content"][0]["text"].strip()
        except Exception:
            return None
    return None


def load_sample_corpus() -> MiniRAG:
    rag = MiniRAG()
    docs = Path(__file__).parent / "sample_docs"
    for f in sorted(docs.glob("*.txt")):
        rag.add_path(f)
    rag.index()
    return rag


def _cli() -> None:  # pragma: no cover
    rag = load_sample_corpus()
    print(f"[MiniRAG] indexed {len(rag.passages)} passages from sample_docs/. "
          f"Ask a question (Ctrl+C to quit).\n")
    try:
        while True:
            q = input("q > ").strip()
            if not q:
                continue
            res = rag.answer(q)
            print(f"\n{res['answer']}\n")
            for c in res["citations"]:
                print(f"   - [{c['source']}] score={c['score']}")
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nbye")


if __name__ == "__main__":
    _cli()
