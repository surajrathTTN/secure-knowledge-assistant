
from sentence_transformers import CrossEncoder


class DocumentReranker:
    """
    Rerank retrieved document chunks using a Cross-Encoder.

    The Cross-Encoder scores how relevant each document
    section is to the employee's question.
    """

    def __init__(
        self,
        model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
    ):
        print("Loading reranking model...")

        self.model = CrossEncoder(model_name)

        print("Reranking model loaded successfully!")

    def rerank(
        self,
        question,
        chunks,
        top_k=3
    ):
        """
        Reorder retrieved chunks based on relevance.

        Args:
            question: Employee's question.
            chunks: Results returned by search_chunks().
            top_k: Number of best chunks to return.

        Returns:
            Reranked chunks with relevance scores.
        """

        if not chunks:
            return []

        # Prepare question-document pairs
        pairs = [
            (question, chunk["content"])
            for chunk in chunks
        ]

        # Calculate relevance scores
        scores = self.model.predict(pairs)

        # Attach scores to corresponding chunks
        reranked_chunks = []

        for chunk, score in zip(chunks, scores):
            result = chunk.copy()
            result["rerank_score"] = float(score)

            reranked_chunks.append(result)

        # Sort by relevance score, highest first
        reranked_chunks.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_chunks[:top_k]
