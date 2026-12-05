import re

SAMPLE_DOCUMENTS = (
    {
        "id": "support",
        "title": "Sample support handbook",
        "keywords": {"support", "hours", "weekends", "weekend", "open", "closed", "contact"},
        "text": "Sample support is open Monday through Friday, 09:00–17:00 UTC.",
        "notes": [
            ({"saturday", "sunday", "weekends", "weekend", "closed"}, "Support is closed on Saturday and Sunday."),
            ({"contact", "email", "message", "order"}, "Include your order number when contacting support about an order."),
        ],
    },
    {
        "id": "returns",
        "title": "Sample returns policy",
        "keywords": {"return", "returns", "refund", "refunds", "window", "exchange"},
        "text": "The sample returns policy allows returns within 30 days of delivery.",
        "notes": [
            ({"start", "starts", "count", "delivery", "delivered", "purchase"}, "The return window begins on the day your order is delivered."),
            ({"request", "number", "proof", "order", "process"}, "Include your order number in your return request."),
        ],
    },
    {
        "id": "shipping",
        "title": "Sample shipping guide",
        "keywords": {"shipping", "delivery", "ship", "shipped", "standard", "dispatch"},
        "text": "Sample standard shipping takes 3–5 business days.",
        "notes": [
            ({"business", "weekends", "weekend", "count", "saturday", "sunday"}, "Weekends do not count toward the standard shipping estimate."),
            ({"track", "tracking", "dispatch", "dispatched"}, "Tracking information is sent after the order is dispatched."),
        ],
    },
)


def sample_catalog() -> list[dict]:
    return [
        {"id": doc["id"], "title": doc["title"], "pages": 1, "url": f"/chat-assets/samples/{doc['id']}.pdf"}
        for doc in SAMPLE_DOCUMENTS
    ]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]+", text.lower()))


def _match(question):
    words = _words(question)
    matched = [doc for doc in SAMPLE_DOCUMENTS if words & doc["keywords"]]
    if words & {"saturday", "sunday"} and not matched:
        matched = [SAMPLE_DOCUMENTS[0]]
    if "returns" in words or "return" in words or "refund" in words:
        # Delivery can describe the starting point of a returns window.
        if not (words & {"shipping", "ship", "compare", "versus"}):
            matched = [doc for doc in matched if doc["id"] != "shipping"]
    return matched


def demo_query(question: str, history=()) -> dict:
    matches = _match(question)
    words = _words(question)
    follow_up = (
        bool(words & {"that", "it", "those", "they", "again", "kitne", "kitni", "matlab"})
        or (len(words) <= 6 and bool(words & {"days", "hours", "when", "long", "more", "why"}))
    )
    ambiguous = words & {"weekends", "weekend", "saturday", "sunday"} and not words & {
        "support", "shipping", "ship", "return", "returns",
    }
    if (not matches and follow_up) or ambiguous:
        for previous in reversed(history):
            previous_matches = _match(previous)
            if previous_matches:
                matches = previous_matches
                break
    answers = [
        " ".join([doc["text"]] + [text for keywords, text in doc["notes"] if words & keywords])
        for doc in matches
    ]
    return {
        "answer": " ".join(answers)
        or "The sample documents cover returns, shipping, and support hours. Ask about one of those topics or switch to your PDFs.",
        "sources": [f"{doc['title']} (p.1)" for doc in matches],
        "reasoning_trace": ["Searched the bundled sample documents"],
        "was_multihop": False,
        "docs_retrieved": len(matches),
        "confidence": float(bool(matches)),
        "sub_queries_used": [],
    }
