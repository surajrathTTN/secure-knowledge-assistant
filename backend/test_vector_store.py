
from pathlib import Path

import pytest
from sentence_transformers import SentenceTransformer

from backend.app.ingestion.loader import load_all_documents
from backend.app.ingestion.chunker import chunk_documents

from backend.retrieval.vector_store import (
    index_chunks,
    search_chunks,
    get_collection
)


BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@pytest.fixture(scope="module")
def vector_store():
    # Load documents
    documents = load_all_documents(str(DOCUMENTS_DIR))

    assert len(documents) == 12

    # Generate chunks
    chunks = chunk_documents(
        documents,
        chunk_size=450,
        overlap=60
    )

    assert len(chunks) == 280

    # Load embedding model once
    model = SentenceTransformer(MODEL_NAME)

    assert model.get_embedding_dimension() == 384

    # Index chunks in ChromaDB
    total_indexed = index_chunks(chunks, model)

    collection = get_collection()

    assert total_indexed == 280
    assert collection.count() == 280

    return {
        "model": model,
        "chunks": chunks,
        "collection": collection
    }


def test_all_chunks_indexed(vector_store):
    assert vector_store["collection"].count() == 280


def test_hr_search_returns_authorized_results(vector_store):
    results = search_chunks(
        question="How many days of annual leave do employees receive?",
        model=vector_store["model"],
        allowed_teams=["hr", "all"],
        top_k=5
    )

    assert results

    assert all(
        result["metadata"]["team"] in ["hr", "all"]
        for result in results
    )


def test_finance_search_returns_authorized_results(vector_store):
    results = search_chunks(
        question="How long should financial audit records be retained?",
        model=vector_store["model"],
        allowed_teams=["finance", "all"],
        top_k=5
    )

    assert results

    assert all(
        result["metadata"]["team"] in ["finance", "all"]
        for result in results
    )


def test_general_user_receives_only_all_team_documents(vector_store):
    results = search_chunks(
        question="What is the annual leave entitlement?",
        model=vector_store["model"],
        allowed_teams=["all"],
        top_k=5
    )

    assert results

    assert all(
        result["metadata"]["team"] == "all"
        for result in results
    )


def test_hr_cannot_receive_finance_documents(vector_store):
    results = search_chunks(
        question="How long must financial records be retained?",
        model=vector_store["model"],
        allowed_teams=["hr", "all"],
        top_k=10
    )

    assert all(
        result["metadata"]["team"] != "finance"
        for result in results
    )


def test_finance_cannot_receive_hr_documents(vector_store):
    results = search_chunks(
        question="What is the salary range for Band C?",
        model=vector_store["model"],
        allowed_teams=["finance", "all"],
        top_k=10
    )

    assert all(
        result["metadata"]["team"] != "hr"
        for result in results
    )
