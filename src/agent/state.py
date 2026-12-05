import operator
from typing import Annotated, TypedDict


class AgentState(TypedDict, total=False):
    query: str
    history: list[str]
    refined_query: str
    retrieved_docs: list[dict]
    reranked_docs: list[dict]
    reasoning_steps: Annotated[list[str], operator.add]
    sub_queries: list[str]
    final_answer: str
    sources: list[str]
    needs_multihop: bool
    confidence_score: float
