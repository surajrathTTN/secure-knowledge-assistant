
import pytest
from sentence_transformers import SentenceTransformer

from backend.retrieval.vector_store import search_chunks
from backend.retrieval.reranker import DocumentReranker


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def reranker_setup():
    # Load embedding model
    embedding_model = SentenceTransformer(MODEL_NAME)

    # Retrieve authorized chunks
    question = "How many annual leaves can an employee take?"

    chunks = search_chunks(
        question=question,
        model=embedding_model,
        allowed_teams=["hr", "all"],
        top_k=10
    )

    assert chunks, "No authorized chunks retrieved"

    # Load reranker
    reranker = DocumentReranker()

    # Rerank results
    results = reranker.rerank(
        question=question,
        chunks=chunks,
        top_k=5
    )

    return {
        "chunks": chunks,
        "results": results,
        "reranker": reranker,
        "question": question
    }


def test_authorized_chunks_retrieved(reranker_setup):
    chunks = reranker_setup["chunks"]

    assert chunks

    assert all(
        chunk["metadata"]["team"] in ["hr", "all"]
        for chunk in chunks
    )


def test_reranker_returns_results(reranker_setup):
    results = reranker_setup["results"]

    assert results
    assert len(results) <= 5


def test_reranker_scores_are_sorted(reranker_setup):
    results = reranker_setup["results"]

    scores = [
        result["rerank_score"]
        for result in results
    ]

    assert scores == sorted(scores, reverse=True)


def test_reranker_preserves_document_metadata(reranker_setup):
    results = reranker_setup["results"]

    for result in results:
        metadata = result["metadata"]

        assert metadata["title"]
        assert metadata["section"]
        assert metadata["team"]
        assert metadata["version"]


def test_reranker_handles_empty_chunks(reranker_setup):
    reranker = reranker_setup["reranker"]

    results = reranker.rerank(
        question="What is the leave policy?",
        chunks=[],
        top_k=5
    )

    assert results == []
