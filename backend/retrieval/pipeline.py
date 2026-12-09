
from backend.retrieval.vector_store import search_chunks


def retrieve_and_rerank(
    question,
    embedding_model,
    reranker,
    allowed_teams,
    candidate_k=10,
    top_k=5
):
    """
    Complete retrieval pipeline:
    1. Retrieve authorized chunks from ChromaDB.
    2. Rerank retrieved chunks.
    3. Return the most relevant evidence.
    """

    if not question or not question.strip():
        return []

    if not allowed_teams:
        return []

    # Step 1: Semantic search with server-authorized teams
    candidates = search_chunks(
        question=question,
        model=embedding_model,
        allowed_teams=allowed_teams,
        top_k=candidate_k
    )

    if not candidates:
        return []

    # Step 2: Rerank the authorized candidates
    results = reranker.rerank(
        question=question,
        chunks=candidates,
        top_k=top_k
    )

    return results
