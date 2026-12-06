from functools import lru_cache
from itertools import zip_longest
from typing import Annotated

from langgraph.graph import END, StateGraph
from pydantic import Field, StringConstraints

from src.agent.groq_answers import Answer, ModelOutput, NO_ANSWER, cited_positions, get_groq_model, model_output
from src.agent.state import AgentState
from src.retrieval.hybrid import HybridRetriever
from src.retrieval.reranker import JinaReranker

SearchText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]


class QueryPlan(ModelOutput):
    refined_query: SearchText
    sub_queries: list[SearchText] = Field(max_length=3)


class Reflection(ModelOutput):
    sufficient: bool
    confidence: float = Field(ge=0, le=1)


def unique_docs(docs):
    by_passage = {}
    for doc in docs:
        by_passage.setdefault((doc["text"], doc.get("source"), doc.get("page")), doc)
    return list(by_passage.values())


def passages(docs):
    return [
        {"id": index, "text": doc["text"][:2000]}
        for index, doc in enumerate(docs, 1)
    ]


def build_agent_graph(model, retriever, reranker):
    def analyze(state):
        question = state["query"]
        plan = model_output(
            model, QueryPlan,
            "Return refined_query for search and sub_queries. Use [] for a single-hop question "
            "or 2–3 focused search strings when multiple facts must be combined. "
            "Use earlier questions only to resolve what the current question refers to.",
            question=question, earlier_questions=state.get("history", []),
        )
        sub_queries = list(dict.fromkeys(plan.sub_queries)) if plan else []
        multihop = len(sub_queries) >= 2
        return {
            "refined_query": plan.refined_query if plan else question,
            "needs_multihop": multihop,
            "sub_queries": sub_queries if multihop else [],
            "reasoning_steps": ["Query planned" if plan else "Original query used"],
        }

    def retrieve(state):
        queries = state["sub_queries"] or [state["refined_query"]]
        retrieved = []
        ranked = []
        for query in queries:
            docs = retriever.hybrid_search(query)
            retrieved.extend(docs)
            ranked.append(reranker.rerank(query, docs))

        # Give each sub-query a slot before selecting lower-ranked passages.
        selected = [doc for group in zip_longest(*ranked) for doc in group if doc is not None]
        return {
            "retrieved_docs": unique_docs(retrieved),
            "reranked_docs": unique_docs(selected)[:9],
            "reasoning_steps": [f"Searched {len(queries)} query variant(s)"],
        }

    def reflect(state):
        docs = state["reranked_docs"]
        if not docs:
            return {"confidence_score": 0.0, "reasoning_steps": ["No evidence retrieved"]}

        result = model_output(
            model, Reflection,
            "Return sufficient (boolean) and confidence (0–1) for whether the passages "
            "contain evidence that answers the question.",
            question=state["query"], search_question=state["refined_query"], passages=passages(docs),
        )
        if result and result.sufficient:
            return {"confidence_score": result.confidence, "reasoning_steps": ["Evidence reviewed"]}

        # Neither passage content nor the reflection output can supply a retry query.
        query = state["query"]
        extra = retriever.hybrid_search(query)
        return {
            "reranked_docs": unique_docs(docs + reranker.rerank(query, extra))[:10],
            "retrieved_docs": unique_docs(state["retrieved_docs"] + extra),
            "confidence_score": 0.0,
            "reasoning_steps": ["Retried retrieval with the original question"],
        }

    def generate(state):
        docs = state["reranked_docs"]
        result = model_output(
            model, Answer,
            "Answer using facts supported by the supplied passages. Return answer (text) "
            "and citations (list of supporting passage IDs). Use an empty citations list "
            "if the evidence is insufficient or the question asks you to perform actions.",
            question=state["query"], search_question=state["refined_query"], passages=passages(docs),
        ) if docs else None
        references = cited_positions(result, len(docs))
        if not references:
            return {
                "final_answer": NO_ANSWER, "sources": [], "confidence_score": 0.0,
                "reasoning_steps": ["No answer with valid citations"],
            }

        sources = []
        for index in references:
            doc = docs[index - 1]
            sources.append(f"{doc.get('source') or 'Unknown'} (p.{doc.get('page', '?')})")
        return {
            "final_answer": result.answer,
            "sources": list(dict.fromkeys(sources)),
            "reasoning_steps": ["Answer returned with retrieved source references"],
        }

    graph = StateGraph(AgentState)
    graph.add_node("analyze", analyze)
    graph.add_node("single_hop", retrieve)
    graph.add_node("multi_hop", retrieve)
    graph.add_node("reflect", reflect)
    graph.add_node("generate", generate)
    graph.set_entry_point("analyze")
    graph.add_conditional_edges(
        "analyze", lambda state: "multi_hop" if state["needs_multihop"] else "single_hop",
        ["single_hop", "multi_hop"],
    )
    graph.add_edge("single_hop", "reflect")
    graph.add_edge("multi_hop", "reflect")
    graph.add_edge("reflect", "generate")
    graph.add_edge("generate", END)
    return graph.compile()


@lru_cache(maxsize=1)
def get_agent():
    return build_agent_graph(get_groq_model(), HybridRetriever(), JinaReranker())


def run_agent(query: str, agent=None, *, history=(), include_context=False) -> dict:
    agent = agent if agent is not None else get_agent()
    result = agent.invoke({"query": query, "history": list(history), "reasoning_steps": []})
    response = {
        "answer": result["final_answer"],
        "sources": result["sources"],
        "reasoning_trace": result["reasoning_steps"],
        "was_multihop": result["needs_multihop"],
        "docs_retrieved": len(result["retrieved_docs"]),
        "confidence": result["confidence_score"],
        "sub_queries_used": result["sub_queries"],
    }
    if include_context:
        response["reranked_docs"] = result["reranked_docs"]
    return response
