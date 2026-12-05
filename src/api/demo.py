import re

SAMPLE_DOCUMENTS = (
    ("Sample support handbook (p.1)", {"support", "hours", "weekends", "weekend", "open"},
     "Sample support is open Monday through Friday, 09:00–17:00 UTC."),
    ("Sample returns policy (p.1)", {"return", "returns", "refund", "refunds", "window"},
     "The sample returns policy allows returns within 30 days of delivery."),
    ("Sample shipping guide (p.1)", {"shipping", "delivery", "ship", "shipped", "standard"},
     "Sample standard shipping takes 3–5 business days."),
)


def demo_query(question: str) -> dict:
    words = set(re.findall(r"[a-z]+", question.lower()))
    matches = [(source, fact) for source, keywords, fact in SAMPLE_DOCUMENTS if words & keywords]
    return {
        "answer": " ".join(fact for _, fact in matches) or "The sample documents do not cover this question.",
        "sources": [source for source, _ in matches],
        "reasoning_trace": ["Searched the bundled sample documents"],
        "was_multihop": False,
        "docs_retrieved": len(matches),
        "confidence": float(bool(matches)),
        "sub_queries_used": [],
    }
