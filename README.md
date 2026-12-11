# rag-eval-harness

A small, honest test harness for a retrieval-augmented question-answering system.
It measures three things on a fixed question set: **is the answer there, is the citation right, and does the system refuse when it should.**

The system under test is [MiniRAG](https://github.com/Danish-Ahmed-Head/minirag-demo) (my own ~150-line demo: chunking, TF-IDF, cosine retrieval, extractive answers). A vendored, unmodified copy is in `system_under_test/rag.py`.

No API key, no install, standard library only (Python 3.10+). Tests need `pytest`.

```bash
python run_eval.py     # prints the tables below, writes results/*.json
python -m pytest -q    # 12 tests: the checks, and the validity of the question file
```

## What is measured

| Metric | Meaning |
|---|---|
| fact@1 | every expected fact string is in the top-1 retrieved passage |
| fact@3 | every expected fact string is in the top-3 passages together (retrieval recall) |
| source@1 / @3 | the expected document is among the top 1 / 3 citations |
| over-refusal | answerable questions where the system returned nothing |
| correct refusal | out-of-scope questions where the system returned nothing |
| median / p95 ms | retrieval time per question, one process, one run |

Data: 3 short policy documents (leave, expenses, security), **30 answerable questions** (24 keyword, 6 paraphrase) and **10 out-of-scope questions** (6 easy, 4 hard: they share words such as "policy" or "password"). Facts are checked as lowercase substrings. A test confirms every expected fact really exists in its source document.

## Results (one run, 11 Dec 2026)

Baseline, MiniRAG as shipped:

| fact@1 | fact@3 | source@1 | source@3 | fact@1 on paraphrases | over-refusal | correct refusal | median ms | p95 ms |
|---|---|---|---|---|---|---|---|---|
| 87% (26/30) | 97% (29/30) | 97% (29/30) | 97% (29/30) | 67% (4/6) | 0% | **0% (0/10)** | 0.02 | 0.03 |

Three findings:

1. **It never refuses.** All 10 out-of-scope questions get a confident answer from some document ("What is the capital of France?" is answered from the leave policy). TF-IDF cosine is above zero whenever one word overlaps, and the code only refuses when the score is exactly zero.
2. **Paraphrases hurt.** fact@1 drops from 92% on keyword questions (22/24) to 67% on paraphrases (4/6). "How much notice before taking a vacation?" retrieves the security policy, because the documents say "annual leave" and never "vacation".
3. **Most remaining misses are ranking inside the right document.** For a09, a15 and a10 the right document ranked first, but another chunk of the same document ranked above the chunk with the fact. The fact was in the top 3 each time.

## Can a score threshold fix the refusals? (no)

I added one rule on top of MiniRAG: refuse if the best cosine score is below a threshold.

| threshold | fact@1 | over-refusal | correct refusal |
|---|---|---|---|
| none (baseline) | 87% | 0% | 0% |
| 0.10 | 87% | 0% | 0% |
| 0.15 | 83% | 3% | 20% |
| 0.20 | 77% | 17% | 50% |
| 0.25 | 70% | 23% | 80% |
| 0.30 | 50% | 47% | 100% |
| 0.35 | 30% | 67% | 100% |

The score ranges overlap: top scores for answerable questions run 0.15 to 0.60 (median 0.32); for out-of-scope questions they run 0.11 to 0.29 (median 0.21). No threshold refuses all 10 without also refusing about half of the answerable questions. The full sweep is in `results/threshold_sweep.json`.

**What I conclude:** a score threshold on TF-IDF is not a refusal mechanism. A real fix needs a different signal: embeddings with a calibrated threshold, a reranker, or an LLM judge that checks whether the passage answers the question. This is the same failure I found in my final-year project Blink, where the "no relevant policy" check never fired.

## Limits (read before you trust the numbers)

- Small and synthetic: 40 questions, 3 documents of about 150 words each. Numbers on real corpora will differ.
- The thresholds were swept on the same 40 questions. They are not tuned on a separate set, and I do not claim they generalise.
- Only the extractive mode (no LLM) was run. The optional LLM-synthesis mode in MiniRAG is **not evaluated** here.
- Fact matching is a substring test. It does not judge wording or reasoning.
- Latency is retrieval time on one Windows machine, one run. At this corpus size it means nothing; it is in the table only because the harness records it.
- I wrote the questions myself after reading the documents, so keyword questions are easier than real user questions.

## Layout

```
data/docs/*.txt            the three documents
data/questions.jsonl       40 questions (built by data/build_questions.py)
rag_eval/checks.py         the three checks, pure functions
rag_eval/systems.py        baseline and threshold wrappers
rag_eval/runner.py         runs a system, aggregates metrics
run_eval.py                entry point
tests/                     12 pytest tests
results/                   JSON from the run above
system_under_test/rag.py   unmodified copy of MiniRAG (MIT)
```

MIT licence.
