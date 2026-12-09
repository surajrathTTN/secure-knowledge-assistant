
import pytest
from sentence_transformers import SentenceTransformer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

SENTENCES = [
    "Employees receive 24 days of annual leave.",
    "Annual leave entitlement is 24 days per year."
]


@pytest.fixture(scope="module")
def embedding_model():
    print("\nLoading embedding model for tests...")

    return SentenceTransformer(MODEL_NAME)


def test_embedding_model_loads(embedding_model):
    assert embedding_model is not None


def test_embedding_generation(embedding_model):
    embeddings = embedding_model.encode(SENTENCES)

    assert len(embeddings) == 2


def test_embedding_dimensions(embedding_model):
    embeddings = embedding_model.encode(SENTENCES)

    assert embeddings.shape[1] == 384


def test_similar_sentences_have_similar_embeddings(embedding_model):
    embeddings = embedding_model.encode(SENTENCES)

    similarity = embedding_model.similarity(
        embeddings[0:1],
        embeddings[1:2]
    )

    assert float(similarity[0][0]) > 0.5
