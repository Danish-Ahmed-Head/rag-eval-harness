"""Run: python run_eval.py   (no key, no install; Python 3.10+)

Writes results/baseline.json, results/threshold_sweep.json and prints a markdown table.
"""
from __future__ import annotations

import json
from pathlib import Path

from rag_eval.runner import load_questions, run, summarise
from rag_eval.systems import Extractive, WithThreshold, build_rag

OUT = Path(__file__).parent / "results"
THRESHOLDS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]


def pct(x: float) -> str:
    return f"{x * 100:.0f}%"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    questions = load_questions()
    rag = build_rag()
    base = run(Extractive(rag), questions)
    (OUT / "baseline.json").write_text(json.dumps(base, indent=2), encoding="utf-8")

    summaries = [summarise(base)]
    for t in THRESHOLDS:
        summaries.append(summarise(run(WithThreshold(rag, t), questions)))
    (OUT / "threshold_sweep.json").write_text(json.dumps(summaries, indent=2), encoding="utf-8")

    print("| system | fact@1 | fact@3 | source@1 | source@3 | fact@1 (paraphrase) | over-refusal | correct refusal | median ms | p95 ms |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for s in summaries:
        print(f"| {s['system']} | {pct(s['fact_top1'])} | {pct(s['fact_top3'])} | {pct(s['source_top1'])} | "
              f"{pct(s['source_top3'])} | {pct(s['fact_top1_paraphrase'])} | {pct(s['over_refusal'])} | "
              f"{pct(s['correct_refusal'])} | {s['latency_median_ms']:.2f} | {s['latency_p95_ms']:.2f} |")

    print("\nBaseline failures (answerable questions where the fact is NOT in the top-1 passage):")
    for r in base["rows"]:
        if r["kind"] == "answerable" and not r["fact_top1"]:
            print(f"  {r['id']} [{r['tag']}] {r['question']}  -> top source: {r['top_source']}  fact@3: {r['fact_top3']}")
    print("\nBaseline out-of-scope questions that were NOT refused:")
    for r in base["rows"]:
        if r["kind"] == "out_of_scope" and not r["refused"]:
            print(f"  {r['id']} [{r['tag']}] {r['question']}  -> top: {r['top_source']} score={r['top_score']}")


if __name__ == "__main__":
    main()
