
from pathlib import Path

import chromadb


# Project directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Persistent database location
CHROMA_PATH = BASE_DIR / "data" / "chroma_db"

COLLECTION_NAME = "knowledge_documents"


def get_collection():
    """
    Create or open a persistent ChromaDB collection.
    """

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"}
    )

    return collection


def prepare_metadata(chunk):
    """
    Prepare chunk metadata for ChromaDB.
    """

    metadata = {
        "doc_id": chunk.doc_id,
        "title": chunk.title,
        "team": chunk.team.lower(),
        "date": chunk.date,
        "version": chunk.version,
        "status": chunk.status.lower(),
        "section": chunk.section,
        "source_file": chunk.source_file
    }

    if chunk.confidentiality is not None:
        metadata["confidentiality"] = chunk.confidentiality

    return metadata


def index_chunks(chunks, model, batch_size=32):
    """
    Generate embeddings and store chunks in ChromaDB.
    """

    collection = get_collection()

    total_indexed = 0

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        # Extract text from chunks
        texts = [
            chunk.content
            for chunk in batch
        ]

        # Generate embeddings
        embeddings = model.encode(
            texts,
            normalize_embeddings=True
        ).tolist()

        # Store in ChromaDB
        collection.upsert(
            ids=[
                chunk.chunk_id
                for chunk in batch
            ],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                prepare_metadata(chunk)
                for chunk in batch
            ]
        )

        total_indexed += len(batch)

    return total_indexed


def search_chunks(
    question,
    model,
    allowed_teams,
    top_k=5
):
    """
    Search documents using semantic similarity.

    Only retrieve documents belonging to authorized teams
    and having current status.
    """

    if not allowed_teams:
        return []

    collection = get_collection()

    total_records = collection.count()

    if total_records == 0:
        return []

    # Convert user question into an embedding
    query_embedding = model.encode(
        [question],
        normalize_embeddings=True
    ).tolist()

    # Apply access-control filters inside ChromaDB
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(top_k, total_records),

        where={
            "$and": [
                {
                    "team": {
                        "$in": [
                            team.lower()
                            for team in allowed_teams
                        ]
                    }
                },
                {
                    "status": "current"
                }
            ]
        },

        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    matches = []

    for i in range(len(results["ids"][0])):

        matches.append({
            "chunk_id": results["ids"][0][i],
            "content": results["documents"][0][i],
            "metadata": results["metadatas"][0][i],
            "distance": results["distances"][0][i]
        })

    return matches
