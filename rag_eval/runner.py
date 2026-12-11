"""Runs a system over data/questions.jsonl and aggregates the results."""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from .checks import score_answerable, score_out_of_scope

QUESTIONS = Path(__file__).resolve().parent.parent / "data" / "questions.jsonl"


def load_questions() -> list[dict]:
    return [json.loads(line) for line in QUESTIONS.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(system, questions: list[dict]) -> dict:
    rows, lat = [], []
    for q in questions:
        res = system.ask(q["question"])
        lat.append(res["latency_ms"])
        s = score_answerable(q, res) if q["kind"] == "answerable" else score_out_of_scope(res)
        top = res["citations"][0] if res["citations"] else None
        rows.append({
            "id": q["id"], "kind": q["kind"], "tag": q["tag"], "question": q["question"],
            "top_source": top["source"] if top else None, "top_score": top["score"] if top else 0.0,
            **s,
        })
    return {"system": system.name, "rows": rows, "latency_ms": lat}


def _rate(rows: list[dict], key: str) -> float:
    return sum(1 for r in rows if r[key]) / len(rows) if rows else float("nan")


def summarise(result: dict) -> dict:
    ans = [r for r in result["rows"] if r["kind"] == "answerable"]
    oos = [r for r in result["rows"] if r["kind"] == "out_of_scope"]
    lat = sorted(result["latency_ms"])
    p95 = lat[min(len(lat) - 1, int(round(0.95 * (len(lat) - 1))))]
    par = [r for r in ans if r["tag"] == "paraphrase"]
    return {
        "system": result["system"],
        "n_answerable": len(ans), "n_out_of_scope": len(oos),
        "fact_top1": _rate(ans, "fact_top1"), "fact_top3": _rate(ans, "fact_top3"),
        "source_top1": _rate(ans, "source_top1"), "source_top3": _rate(ans, "source_top3"),
        "fact_top1_paraphrase": _rate(par, "fact_top1"),
        "over_refusal": _rate(ans, "refused"),          # answerable questions wrongly refused
        "correct_refusal": _rate(oos, "refused"),       # out-of-scope questions correctly refused
        "latency_median_ms": statistics.median(lat), "latency_p95_ms": p95,
    }
