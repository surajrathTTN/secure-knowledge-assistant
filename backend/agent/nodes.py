
from backend.retrieval.pipeline import retrieve_and_rerank


RELEVANCE_THRESHOLD = -1.5


def create_retrieve_node(embedding_model, reranker):

    def retrieve_node(state):

        question = (
            state.get("rewritten_question")
            or state["question"]
        )

        results = retrieve_and_rerank(
            question=question,
            embedding_model=embedding_model,
            reranker=reranker,
            allowed_teams=state["allowed_teams"],
            candidate_k=10,
            top_k=5
        )

        print("\n========== RETRIEVAL NODE ==========")
        print("Question:", question)
        print("Allowed teams:", state["allowed_teams"])
        print("Retrieved chunks:", len(results))

        for index, chunk in enumerate(results, start=1):
            metadata = chunk.get("metadata", {})

            print(f"\n--- RESULT {index} ---")
            print("Rerank score:", chunk.get("rerank_score"))
            print("Document:", metadata.get("title"))
            print("Section:", metadata.get("section"))
            print("Team:", metadata.get("team"))
            print("Version:", metadata.get("version"))
            print("Content:", chunk.get("content", "")[:600])

        return {
            "retrieved_chunks": results
        }

    return retrieve_node


def relevance_node(state):

    chunks = state.get("retrieved_chunks", [])

    if not chunks:
        print("No retrieved chunks found")
        return {"is_relevant": False}

    best_result = chunks[0]
    best_score = best_result["rerank_score"]
    metadata = best_result["metadata"]

    is_relevant = best_score >= RELEVANCE_THRESHOLD

    print("\n========== RELEVANCE NODE ==========")
    print("Best score:", best_score)
    print("Document:", metadata.get("title"))
    print("Section:", metadata.get("section"))
    print("Threshold:", RELEVANCE_THRESHOLD)
    print("Relevant:", is_relevant)

    return {
        "is_relevant": is_relevant
    }
