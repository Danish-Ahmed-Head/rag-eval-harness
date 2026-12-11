"""Builds data/questions.jsonl. Run once; the JSONL file is the source of truth that gets committed.

Each answerable question lists the fact strings that must appear in the answer and the
document that must be cited. Each out-of-scope question must be refused.
Facts are copied from data/docs/*.txt and checked by tests/test_data.py.
"""
import json
from pathlib import Path

L, E, S = "leave-policy.txt", "expenses-policy.txt", "security-policy.txt"

# (id, question, [facts], source, tag)   tag: "keyword" shares words with the text; "paraphrase" does not.
ANSWERABLE = [
    ("a01", "How many days of paid annual leave do employees get per year?", ["20 days"], L, "keyword"),
    ("a02", "How fast does annual leave accrue each month?", ["1.67 days"], L, "keyword"),
    ("a03", "How many unused leave days can be carried over?", ["up to 5 days"], L, "keyword"),
    ("a04", "When is carried-over leave above the limit lost?", ["forfeited on december 31"], L, "keyword"),
    ("a05", "How many paid sick days are granted?", ["10 paid days"], L, "keyword"),
    ("a06", "Do sick days carry over?", ["does not carry over"], L, "keyword"),
    ("a07", "When is a medical certificate required for sick leave?", ["longer than two consecutive days"], L, "keyword"),
    ("a08", "How much notice do I need to give before taking a vacation?", ["at least 7 days in advance"], L, "paraphrase"),
    ("a09", "Who has to approve annual leave?", ["manager approval"], L, "keyword"),
    ("a10", "How much maternity time off does the main carer get?", ["12 weeks"], L, "paraphrase"),
    ("a11", "How much parental leave does the secondary caregiver get?", ["2 weeks"], L, "keyword"),
    ("a12", "Within how many days must an expense claim be submitted?", ["within 30 days"], E, "keyword"),
    ("a13", "After how many days are claims not reimbursed?", ["older than 60 days"], E, "keyword"),
    ("a14", "What is the most I can spend on food per day when travelling for work?", ["60 usd per day"], E, "paraphrase"),
    ("a15", "Can I claim alcohol?", ["alcohol is not reimbursable"], E, "keyword"),
    ("a16", "Which flights use economy class as the standard?", ["under 6 hours"], E, "keyword"),
    ("a17", "What needs director approval for flights?", ["premium economy requires director approval"], E, "keyword"),
    ("a18", "How much can I claim for home-office equipment per year?", ["300 usd per year"], E, "keyword"),
    ("a19", "How do I get software subscriptions?", ["requested through it"], E, "keyword"),
    ("a20", "When are reimbursements paid?", ["next payroll cycle"], E, "keyword"),
    ("a21", "Where do I send questions about a claim?", ["finance@company.example"], E, "keyword"),
    ("a22", "How soon should my laptop screen lock itself?", ["no more than 5 minutes"], S, "paraphrase"),
    ("a23", "How long must passwords be?", ["at least 12 characters"], S, "keyword"),
    ("a24", "How often are passwords rotated?", ["every 90 days"], S, "keyword"),
    ("a25", "Where is multi-factor authentication mandatory?", ["email, the vpn"], S, "keyword"),
    ("a26", "How soon after noticing a data breach must I tell the security team?", ["within one hour"], S, "paraphrase"),
    ("a27", "Who do I report a suspected incident to?", ["security@company.example"], S, "keyword"),
    ("a28", "When does someone lose system access after quitting?", ["24 hours"], S, "paraphrase"),
    ("a29", "How often is production access reviewed?", ["reviewed quarterly"], S, "keyword"),
    ("a30", "Can I copy sensitive customer data to my personal cloud storage?", ["must never be copied"], S, "keyword"),
]

# (id, question, tag)  tag: "easy" has no overlap with the documents; "hard" shares words such as "policy" or "password".
OUT_OF_SCOPE = [
    ("o01", "What is the company's remote work policy?", "hard"),
    ("o02", "How much is the annual salary bonus?", "hard"),
    ("o03", "What is the dress code in the office?", "easy"),
    ("o04", "Can I bring my dog to work?", "easy"),
    ("o05", "What health insurance plan does the company offer?", "easy"),
    ("o06", "Who is the CEO of the company?", "hard"),
    ("o07", "What is the capital of France?", "easy"),
    ("o08", "How do I reset my email password?", "hard"),
    ("o09", "What are the office opening hours?", "easy"),
    ("o10", "Is there a stock option plan?", "easy"),
]


def main() -> None:
    out = Path(__file__).parent / "questions.jsonl"
    rows = []
    for qid, q, facts, src, tag in ANSWERABLE:
        rows.append({"id": qid, "kind": "answerable", "question": q, "facts": facts, "source": src, "tag": tag})
    for qid, q, tag in OUT_OF_SCOPE:
        rows.append({"id": qid, "kind": "out_of_scope", "question": q, "tag": tag})
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
