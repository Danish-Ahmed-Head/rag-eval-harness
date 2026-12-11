import pytest

from rag_eval.checks import facts_present, norm, refused, score_answerable, score_out_of_scope, source_cited


def cite(source, text="x", score=0.5):
    return {"source": source, "text": text, "score": score}


def test_norm_collapses_whitespace_and_case():
    assert norm("Forfeited  on\nDecember 31.") == "forfeited on december 31."


def test_facts_present_requires_all_facts():
    assert facts_present(["20 days", "1.67 days"], ["20 days a year, 1.67 days a month"])
    assert not facts_present(["20 days", "1.67 days"], ["20 days a year"])


def test_facts_present_ignores_line_breaks():
    assert facts_present(["forfeited on december 31"], ["forfeited on\nDecember 31."])


def test_facts_present_rejects_empty_fact_list():
    with pytest.raises(ValueError):
        facts_present([], ["anything"])


def test_source_cited_respects_top_n():
    cites = [cite("a.txt"), cite("b.txt")]
    assert source_cited("b.txt", cites, 2)
    assert not source_cited("b.txt", cites, 1)


def test_refused_means_no_citations():
    assert refused({"citations": []})
    assert not refused({"citations": [cite("a.txt")]})


def test_score_answerable_distinguishes_top1_from_top3():
    q = {"facts": ["20 days"], "source": "leave-policy.txt"}
    res = {"citations": [cite("expenses-policy.txt", "60 usd"), cite("leave-policy.txt", "20 days of leave")]}
    s = score_answerable(q, res)
    assert s == {"refused": False, "fact_top1": False, "fact_top3": True, "source_top1": False, "source_top3": True}


def test_score_answerable_when_refused_scores_zero():
    q = {"facts": ["20 days"], "source": "leave-policy.txt"}
    s = score_answerable(q, {"citations": []})
    assert s["refused"] and not s["fact_top1"] and not s["source_top3"]


def test_score_out_of_scope():
    assert score_out_of_scope({"citations": []}) == {"refused": True}
    assert score_out_of_scope({"citations": [cite("a.txt")]}) == {"refused": False}
