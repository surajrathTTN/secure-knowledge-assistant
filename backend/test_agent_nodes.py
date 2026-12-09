
import pytest
from sentence_transformers import SentenceTransformer

from backend.agent.nodes import (
    create_retrieve_node,
    relevance_node
)
from backend.agent.state import KnowledgeAssistantState
from backend.retrieval.reranker import DocumentReranker


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def create_test_state():
    return KnowledgeAssistantState(
        question="How many annual leaves can I take?",
        team="hr",
        allowed_teams=["hr", "all"],
        retrieved_chunks=[],
        rewritten_question=None,
        rewrite_count=0,
        is_relevant=False,
        answer="",
        citations=[]
    )


@pytest.fixture(scope="module")
def agent_node_setup():
    embedding_model = SentenceTransformer(MODEL_NAME)
    reranker = DocumentReranker()

    retrieve_node = create_retrieve_node(
        embedding_model,
        reranker
    )

    state = create_test_state()

    retrieval_result = retrieve_node(state)

    state.update(retrieval_result)

    return {
        "retrieve_node": retrieve_node,
        "state": state
    }


def test_retrieval_node_returns_chunks(agent_node_setup):
    state = agent_node_setup["state"]

    assert state["retrieved_chunks"]


def test_retrieval_node_respects_team_permissions(agent_node_setup):
    state = agent_node_setup["state"]

    assert all(
        chunk["metadata"]["team"] in ["hr", "all"]
        for chunk in state["retrieved_chunks"]
    )


def test_relevance_node_identifies_relevant_content(agent_node_setup):
    state = agent_node_setup["state"]

    result = relevance_node(state)

    assert result["is_relevant"] is True


def test_relevance_node_rejects_irrelevant_content():
    state = create_test_state()

    state["retrieved_chunks"] = [
        {
            "content": "This document discusses an unrelated topic.",
            "metadata": {
                "title": "Employee Handbook 2026",
                "section": "Unrelated Topic",
                "team": "all"
            },
            "rerank_score": -10.0
        }
    ]

    result = relevance_node(state)

    assert result["is_relevant"] is False


def test_relevance_node_handles_empty_results():
    state = create_test_state()

    state["retrieved_chunks"] = []

    result = relevance_node(state)

    assert result["is_relevant"] is False
