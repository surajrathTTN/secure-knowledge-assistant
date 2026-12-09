
import pytest
from sentence_transformers import SentenceTransformer

from backend.retrieval.reranker import DocumentReranker
from backend.retrieval.pipeline import retrieve_and_rerank


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def retrieval_setup():
    question = "How many annual leaves can an employee take?"

    # Load embedding model
    embedding_model = SentenceTransformer(MODEL_NAME)

    # Load reranker
    reranker = DocumentReranker()

    # Execute complete retrieval pipeline
    results = retrieve_and_rerank(
        question=question,
        embedding_model=embedding_model,
        reranker=reranker,
        allowed_teams=["hr", "all"],
        candidate_k=10,
        top_k=5
    )

    return results


def test_retrieval_returns_results(retrieval_setup):
    assert retrieval_setup


def test_retrieval_respects_top_k(retrieval_setup):
    assert len(retrieval_setup) <= 5


def test_retrieval_respects_team_access(retrieval_setup):
    assert all(
        item["metadata"]["team"] in ["hr", "all"]
        for item in retrieval_setup
    )


def test_results_sorted_by_relevance(retrieval_setup):
    results = retrieval_setup

    assert all(
        results[i]["rerank_score"] >= results[i + 1]["rerank_score"]
        for i in range(len(results) - 1)
    )


def test_annual_leave_section_ranked_first(retrieval_setup):
    assert retrieval_setup[0]["metadata"]["section"] == "Annual Leave"


def test_empty_question_returns_no_results():
    embedding_model = None
    reranker = None

    results = retrieve_and_rerank(
        question="",
        embedding_model=embedding_model,
        reranker=reranker,
        allowed_teams=["hr", "all"],
        candidate_k=10,
        top_k=5
    )

    assert results == []


def test_empty_allowed_teams_returns_no_results():
    results = retrieve_and_rerank(
        question="How many annual leaves can an employee take?",
        embedding_model=None,
        reranker=None,
        allowed_teams=[],
        candidate_k=10,
        top_k=5
    )

    assert results == []
