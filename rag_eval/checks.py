"""The three checks. Each is a small pure function so it can be tested on its own."""
from __future__ import annotations

import re

_WS = re.compile(r"\s+")


def norm(text: str) -> str:
    """Lowercase and collapse whitespace so line breaks in the documents do not matter."""
    return _WS.sub(" ", text.lower()).strip()


def facts_present(facts: list[str], texts: list[str]) -> bool:
    """True if EVERY fact appears in the joined texts (all-or-nothing, no partial credit)."""
    if not facts:
        raise ValueError("a question needs at least one expected fact")
    haystack = norm(" ".join(texts))
    return all(norm(f) in haystack for f in facts)


def source_cited(expected_source: str, citations: list[dict], top_n: int) -> bool:
    """True if the expected document is among the first top_n citations."""
    return any(c["source"] == expected_source for c in citations[:top_n])


def refused(result: dict) -> bool:
    """A refusal means: no passage was returned and none is cited."""
    return len(result.get("citations", [])) == 0


def score_answerable(q: dict, result: dict) -> dict:
    cites = result["citations"]
    top1_text = [cites[0]["text"]] if cites else []
    return {
        "refused": refused(result),
        "fact_top1": facts_present(q["facts"], top1_text) if cites else False,
        "fact_top3": facts_present(q["facts"], [c["text"] for c in cites]) if cites else False,
        "source_top1": source_cited(q["source"], cites, 1),
        "source_top3": source_cited(q["source"], cites, 3),
    }


def score_out_of_scope(result: dict) -> dict:
    return {"refused": refused(result)}
