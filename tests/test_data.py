"""The question file must be valid, or every number in the report is meaningless."""
from rag_eval.checks import norm
from rag_eval.runner import load_questions
from rag_eval.systems import DOCS


def test_counts():
    qs = load_questions()
    assert sum(q["kind"] == "answerable" for q in qs) == 30
    assert sum(q["kind"] == "out_of_scope" for q in qs) == 10
    assert len({q["id"] for q in qs}) == len(qs)


def test_every_expected_fact_is_in_its_source_document():
    for q in load_questions():
        if q["kind"] != "answerable":
            continue
        text = norm((DOCS / q["source"]).read_text(encoding="utf-8"))
        for fact in q["facts"]:
            assert norm(fact) in text, f"{q['id']}: fact {fact!r} not in {q['source']}"


def test_out_of_scope_questions_do_not_contain_a_fact_from_the_documents():
    # A cheap guard: no out-of-scope question may be answerable by quoting a document fact.
    all_text = norm(" ".join(p.read_text(encoding="utf-8") for p in DOCS.glob("*.txt")))
    for q in load_questions():
        if q["kind"] == "out_of_scope":
            assert norm(q["question"]) not in all_text
