
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

from backend.app.ingestion.loader import load_all_documents
from backend.app.ingestion.chunker import chunk_documents
from backend.retrieval.reranker import DocumentReranker


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = PROJECT_ROOT / "data" / "documents"
OUTPUT_DIR = PROJECT_ROOT / "evaluation"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

QUESTIONS = [
    {
        "question": "How many days of annual leave do employees get?",
        "team": "hr",
        "doc": "Leave Policy",
        "section": "Annual Leave"
    },
    {
        "question": "What is the salary range for Band C?",
        "team": "hr",
        "doc": "Salary Bands",
        "section": "Band Structure"
    },
    {
        "question": "How long does HR have to complete an investigation?",
        "team": "hr",
        "doc": "Disciplinary Process",
        "section": "Investigation"
    },
    {
        "question": "What is the daily meal allowance for international travel?",
        "team": "finance",
        "doc": "Expense Policy",
        "section": "Meal Allowance"
    },
    {
        "question": "How long must financial records be kept?",
        "team": "finance",
        "doc": "Audit Checklist",
        "section": "Record Retention"
    },
    {
        "question": "Who must approve a 7500 USD purchase?",
        "team": "finance",
        "doc": "Budget and Purchase Approval Guideline",
        "section": "Approval Limits"
    },
    {
        "question": "What are the office hours?",
        "team": "general",
        "doc": "Office Hours",
        "section": "Office Hours"
    },
    {
        "question": "How soon must a conflict of interest be declared?",
        "team": "general",
        "doc": "Code of Conduct",
        "section": "Conflicts of Interest"
    },
    {
        "question": "How long must passwords be?",
        "team": "general",
        "doc": "IT Security Handbook",
        "section": "Passwords"
    },
    {
        "question": "What is the annual learning budget?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Annual Learning Budget"
    },
    {
        "question": "How many paid holidays does the company observe?",
        "team": "general",
        "doc": "Office Hours",
        "section": "Company Holidays"
    },
    {
        "question": "What is the retirement match?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Retirement"
    },
    {
        "question": "How many counselling sessions does the EAP offer?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Employee Assistance"
    },
    {
        "question": "How often are laptops replaced?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Equipment"
    },
    {
        "question": "What is the on-call allowance?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "On-Call"
    },
    {
        "question": "What is the referral bonus?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Referral"
    },
    {
        "question": "What relocation lump sum applies to an international move?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Relocation"
    },
    {
        "question": "How many paid volunteering days are there?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Volunteering"
    },
    {
        "question": "How soon must a new manager complete Manager Essentials training?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Manager Essentials"
    },
    {
        "question": "What is the notice period for a confirmed people manager?",
        "team": "general",
        "doc": "Employee Handbook",
        "section": "Notice"
    }
]


def matches_expected(chunk, expected):
    metadata = chunk["metadata"]

    return (
        expected["doc"].lower() in metadata.get("title", "").lower()
        and expected["section"].lower()
        in metadata.get("section", "").lower()
    )


def evaluate_strategy(
    documents,
    embedding_model,
    reranker,
    chunk_size,
    overlap
):
    chunks = chunk_documents(
        documents,
        chunk_size=chunk_size,
        overlap=overlap
    )

    results = []

    for item in QUESTIONS:
        allowed_teams = [item["team"], "all"]

        authorized_chunks = [
            chunk for chunk in chunks
            if chunk.team.lower() in allowed_teams
            and chunk.status.lower() == "current"
        ]

        if not authorized_chunks:
            results.append({
                "question": item["question"],
                "hit": False,
                "reason": "No authorized chunks"
            })
            continue

        texts = [chunk.content for chunk in authorized_chunks]

        embeddings = embedding_model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False
        )

        query_embedding = embedding_model.encode(
            [item["question"]],
            normalize_embeddings=True,
            show_progress_bar=False
        )[0]

        similarities = embeddings @ query_embedding

        ranked_indices = similarities.argsort()[::-1][:10]

        candidates = []

        for index in ranked_indices:
            chunk = authorized_chunks[int(index)]

            candidates.append({
                "chunk_id": chunk.chunk_id,
                "content": chunk.content,
                "metadata": {
                    "title": chunk.title,
                    "section": chunk.section,
                    "team": chunk.team
                }
            })

        top_results = reranker.rerank(
            question=item["question"],
            chunks=candidates,
            top_k=5
        )

        hit = any(
            matches_expected(chunk, item)
            for chunk in top_results
        )

        results.append({
            "question": item["question"],
            "expected_document": item["doc"],
            "expected_section": item["section"],
            "hit": hit
        })

    hits = sum(result["hit"] for result in results)

    return {
        "chunk_size": chunk_size,
        "overlap": overlap,
        "total_chunks": len(chunks),
        "total_questions": len(QUESTIONS),
        "hits_at_5": hits,
        "hit_at_5_percent": round(
            hits / len(QUESTIONS) * 100, 2
        ),
        "results": results
    }


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading documents...")

    documents = load_all_documents(str(DOCUMENTS_DIR))

    print(f"Loaded {len(documents)} documents.")

    print("Loading embedding model...")

    embedding_model = SentenceTransformer(MODEL_NAME)

    print("Loading reranker...")

    reranker = DocumentReranker()

    print("\nEvaluating current chunking strategy...")

    current = evaluate_strategy(
        documents,
        embedding_model,
        reranker,
        chunk_size=450,
        overlap=60
    )

    print("\nEvaluating smaller chunking strategy...")

    smaller = evaluate_strategy(
        documents,
        embedding_model,
        reranker,
        chunk_size=150,
        overlap=30
    )

    report = {
        "evaluation_name": "Secure Knowledge Assistant Retrieval Evaluation",
        "current_strategy": current,
        "smaller_strategy": smaller
    }

    output_file = OUTPUT_DIR / "evaluation_results.json"

    with output_file.open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    print("\n========== EVALUATION RESULTS ==========")

    for result in [current, smaller]:
        print(
            f"\nChunk size: {result['chunk_size']}"
            f"\nOverlap: {result['overlap']}"
            f"\nTotal chunks: {result['total_chunks']}"
            f"\nHit@5: {result['hits_at_5']}/"
            f"{result['total_questions']}"
            f" ({result['hit_at_5_percent']}%)"
        )

    print(f"\nResults saved to: {output_file}")


if __name__ == "__main__":
    main()
