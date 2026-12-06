import json
import os
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

DEFAULT_INDEX = Path(__file__).with_name("research_data") / "index.json"
STOP_WORDS = set(
    "a an and are as at about be been by can could did do does for from how i in is it me more of on "
    "or please should tell than that the their them there these they this those to was were what "
    "when where which who why will with would you your define explain paper says have has said "
    "hai kya kitna kitni kitne mujhe ka ki ke ko se mein ma bhi aur pe".split()
)


def index_path():
    return Path(os.getenv("AGENTRAG_RESEARCH_INDEX") or DEFAULT_INDEX)


def tokens(text):
    text = re.sub(r"\b([a-z]{1,4})[-\u2010\u2011]([a-z]{2,5})\b", r"\1\2", text.casefold())
    return [
        word.removesuffix("s") if len(word) > 4 and word.endswith("s") else word
        for word in re.findall(r"[^\W_]+", text)
        if len(word) > 1 and word not in STOP_WORDS
    ]


class ResearchIndex:
    def __init__(self, corpus):
        self.documents = corpus["documents"]
        self.passages = corpus["passages"]
        self.by_id = {doc["id"]: doc for doc in self.documents}
        self.document_terms = {
            doc["id"]: set(tokens(Path(doc["name"]).stem))
            for doc in self.documents
        }
        passage_tokens = [tokens(passage["text"]) for passage in self.passages]
        self.term_sets = [set(words) for words in passage_tokens]
        self.frequencies = Counter(word for words in self.term_sets for word in words)
        self.ranker = BM25Okapi(passage_tokens)

    def answer(self, question, history):
        latest = set(tokens(question))
        contextual = re.search(r"\b(it|its|that|they|those|again|more|matlab|kitne|kitni)\b", question, re.I)
        previous = set()
        if contextual or not latest:
            for earlier in reversed(history):
                candidate = set(tokens(earlier))
                if candidate & self.frequencies.keys():
                    previous = candidate
                    break

        current = self.ranker.get_scores(sorted(latest))
        context = self.ranker.get_scores(sorted(previous))
        scores = current + 0.65 * context
        # Titles help distinguish acronyms found in several papers.
        for index, passage in enumerate(self.passages):
            names = self.document_terms[passage["document"]]
            scores[index] += 1.5 * len(latest & names) + 0.7 * len(previous & names)

        matches = []
        seen = set()
        best = None
        for index in np.argsort(-scores, kind="stable"):
            score = scores[index]
            if score <= 0 or (best is not None and score < best * 0.38):
                break
            passage = self.passages[index]
            terms = self.term_sets[index]
            if not (latest | previous) & terms:
                continue
            document = self.by_id[passage["document"]]
            label = f"{document['name']} (p.{passage['page']})"
            if label in seen:
                continue
            seen.add(label)
            matches.append((label, passage["text"]))
            best = score if best is None else best
            if len(matches) == 3:
                break

        return {
            "answer": "\n\n".join(text for _, text in matches)
            or "I couldn’t find a matching passage in the research PDFs. Try a paper title, acronym, or specific term.",
            "sources": [label for label, _ in matches],
        }


@lru_cache(maxsize=1)
def research_index():
    with index_path().open(encoding="utf-8") as document:
        return ResearchIndex(json.load(document))
