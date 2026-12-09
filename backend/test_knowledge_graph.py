
import copy

import pytest
from sentence_transformers import SentenceTransformer

import backend.agent.nodes as agent_nodes

from backend.agent.graph import create_knowledge_graph
from backend.agent.llm_client import (
    rewrite_question,
    generate_answer
)
from backend.retrieval.reranker import DocumentReranker


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

INITIAL_STATE = {
    "question": "How many annual leaves can I take?",
    "team": "hr",
    "allowed_teams": ["hr", "all"],
    "retrieved_chunks": [],
    "rewritten_question": None,
    "rewrite_count": 0,
    "is_relevant": False,
    "answer": "",
    "citations": []
}


@pytest.fixture(scope="module")
def knowledge_graph():
    print("\nLoading embedding model...")

    embedding_model = SentenceTransformer(MODEL_NAME)

    print("Loading reranker...")

    reranker = DocumentReranker()

    print("Creating LangGraph...")

    graph = create_knowledge_graph(
        embedding_model=embedding_model,
        reranker=reranker,
        rewrite_fn=rewrite_question,
        answer_fn=generate_answer
    )

    return graph


def test_relevant_question_returns_answer_and_citations(
    knowledge_graph,
    monkeypatch
):
    monkeypatch.setattr(
        agent_nodes,
        "RELEVANCE_THRESHOLD",
        -1.5
    )

    result = knowledge_graph.invoke(copy.deepcopy(INITIAL_STATE))

    assert result["answer"]

    assert result["citations"]

    assert result["rewrite_count"] == 0

    assert "24 days" in result["answer"]

    assert any(
        citation.get("document") == "Leave Policy"
        and citation.get("section") == "Annual Leave"
        and citation.get("version") == "2.0"
        for citation in result["citations"]
    )


def test_unsupported_question_is_rewritten_once_and_refused(
    knowledge_graph,
    monkeypatch
):
    monkeypatch.setattr(
        agent_nodes,
        "RELEVANCE_THRESHOLD",
        999999
    )

    refusal_state = copy.deepcopy(INITIAL_STATE)

    refusal_state["question"] = (
        "What is the company policy about flying to Mars?"
    )

    result = knowledge_graph.invoke(refusal_state)

    assert result["rewrite_count"] == 1

    assert result["answer"] == (
        "I don't know based on the available documents."
    )

    assert result["citations"] == []
