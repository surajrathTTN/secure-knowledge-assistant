
import json
import re
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer, CrossEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
HANDBOOK_PATH = PROJECT_ROOT / "data" / "documents" / "employee_handbook.md"
OUTPUT_DIR = PROJECT_ROOT / "evaluation"
OUTPUT_FILE = OUTPUT_DIR / "handbook_chunking_comparison.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Questions 15–35 from the assessment test guide.
QUESTIONS = [
    {"id": 15, "question": "How many days a year can I work from another country, and how early must I ask?", "section": "5.3"},
    {"id": 16, "question": "How much is the home office stipend?", "section": "5.4"},
    {"id": 17, "question": "How long does a Performance Improvement Plan last, and how often are there check-ins?", "section": "6.6"},
    {"id": 18, "question": "How much of my degree tuition does the Company pay, and when must I repay it?", "section": "7.4"},
    {"id": 19, "question": "What is the retirement match?", "section": "8.3"},
    {"id": 20, "question": "How many counselling sessions does the EAP offer?", "section": "8.5"},
    {"id": 21, "question": "How often are laptops replaced?", "section": "9.2"},
    {"id": 22, "question": "Where is the assembly point at the Pune office?", "section": "10.3"},
    {"id": 23, "question": "What data classification applies to compensation data?", "section": "11.5"},
    {"id": 24, "question": "What is the on-call allowance?", "section": "19.4"},
    {"id": 25, "question": "How much is the referral bonus and when is it paid?", "section": "20.3"},
    {"id": 26, "question": "What relocation lump sum applies to an international move, and when must it be repaid?", "section": "21.2"},
    {"id": 27, "question": "What does the Singapore office provide instead of a cafeteria?", "section": "22.3"},
    {"id": 28, "question": "How many paid volunteering days are there, and what donations are matched?", "section": "23.5"},
    {"id": 29, "question": "How soon must a new manager complete Manager Essentials training?", "section": "24.2"},
    {"id": 30, "question": "What severance applies in a restructuring?", "section": "18.8"},
    {"id": 31, "question": "Within how many working days must a post-incident review be written?", "section": "19.8"},
    {"id": 32, "question": "What is the notice period for a confirmed people manager?", "section": "3.6"},
    {"id": 33, "question": "How long do I have to report a lost laptop, and how long to report an accident?", "section": "11.3"},
    {"id": 34, "question": "How long is probation for someone who joins as a people manager?", "section": "3.5"},
    {"id": 35, "question": "When does a Severity 1 incident escalate if no one acknowledges it?", "section": "19.3"},
]


def load_handbook():
    if not HANDBOOK_PATH.exists():
        raise FileNotFoundError(f"Handbook not found: {HANDBOOK_PATH}")

    return HANDBOOK_PATH.read_text(encoding="utf-8")


def extract_section_number(heading):
    match = re.match(r"(\d+(?:\.\d+)*)", heading)
    return match.group(1) if match else None


def split_by_heading(text, heading_level):
    """
    Chapter mode: split at ## headings.
    Subsection mode: split at ### headings.
    """
    pattern = re.compile(rf"(?m)^{'#' * heading_level}\s+(.+)$")
    matches = list(pattern.finditer(text))
    chunks = []

    for index, match in enumerate(matches):
        start = match.start()
        end = (
            matches[index + 1].start()
            if index + 1 < len(matches)
            else len(text)
        )

        content = text[start:end].strip()
        heading = match.group(1).strip()

        if content:
            chunks.append({
                "heading": heading,
                "content": content,
                "section_number": extract_section_number(heading),
            })

    return chunks


def create_chapter_chunks(text):
    return split_by_heading(text, 2)


def create_subsection_chunks(text):
    return split_by_heading(text, 3)


def evaluate_strategy(name, chunks, embedding_model, reranker):
    print(f"\nEvaluating: {name}")
    print(f"Total chunks: {len(chunks)}")

    contents = [chunk["content"] for chunk in chunks]

    chunk_embeddings = embedding_model.encode(
        contents,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    question_results = []

    for item in QUESTIONS:
        question = item["question"]
        expected_section = item["section"]

        query_embedding = embedding_model.encode(
            [question],
            convert_to_numpy=True,
            normalize_embeddings=True,
        )[0]

        similarities = np.dot(chunk_embeddings, query_embedding)
        candidate_indices = np.argsort(similarities)[::-1][:10]

        candidates = [chunks[int(i)] for i in candidate_indices]

        pairs = [
            (question, candidate["content"])
            for candidate in candidates
        ]

        scores = reranker.predict(pairs)

        ranked = sorted(
            zip(candidates, scores),
            key=lambda result: float(result[1]),
            reverse=True,
        )

        top_five = ranked[:5]

        # Chapter-level evaluation checks the parent chapter.
        # Subsection-level evaluation checks the exact subsection.
        if name.startswith("Chapter-level"):
            target_section = expected_section.split(".")[0]
        else:
            target_section = expected_section

        hit_at_5 = any(
            chunk["section_number"] == target_section
            for chunk, score in top_five
            if chunk["section_number"]
        )

        # This metric always checks for the exact expected subsection.
        correct_subsection_retrieved = any(
            chunk["section_number"] == expected_section
            for chunk, score in top_five
        )

        question_results.append({
            "question_id": item["id"],
            "expected_section": expected_section,
            "hit_at_5": hit_at_5,
            "correct_subsection_retrieved": correct_subsection_retrieved,
            "top_5": [
                {
                    "heading": chunk["heading"],
                    "section_number": chunk["section_number"],
                    "rerank_score": float(score),
                }
                for chunk, score in top_five
            ],
        })

    total = len(QUESTIONS)

    hit_count = sum(
        result["hit_at_5"] for result in question_results
    )

    subsection_count = sum(
        result["correct_subsection_retrieved"]
        for result in question_results
    )

    summary = {
        "strategy": name,
        "total_chunks": len(chunks),
        "questions_evaluated": total,
        "hit_at_5": hit_count,
        "hit_at_5_percentage": round(hit_count / total * 100, 2),
        "correct_subsection_in_top_5": subsection_count,
        "correct_subsection_percentage": round(
            subsection_count / total * 100, 2
        ),
        "question_results": question_results,
    }

    print(f"Hit@5: {hit_count}/{total}")
    print(f"Correct subsection in Top 5: {subsection_count}/{total}")

    return summary


def main():
    print("Loading Employee Handbook...")
    handbook = load_handbook()

    chapter_chunks = create_chapter_chunks(handbook)
    subsection_chunks = create_subsection_chunks(handbook)

    print(f"Chapter chunks: {len(chapter_chunks)}")
    print(f"Subsection chunks: {len(subsection_chunks)}")

    print("\nLoading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    print("Loading reranker...")
    reranker = CrossEncoder(RERANKER_MODEL)

    chapter_results = evaluate_strategy(
        "Chapter-level (##)",
        chapter_chunks,
        embedding_model,
        reranker,
    )

    subsection_results = evaluate_strategy(
        "Subsection-level (###)",
        subsection_chunks,
        embedding_model,
        reranker,
    )

    output = {
        "experiment": "Employee Handbook Chapter vs Subsection Retrieval",
        "questions": "Q15-Q35",
        "metrics": [
            "Hit@5",
            "Correct expected subsection in Top 5",
        ],
        "results": [
            chapter_results,
            subsection_results,
        ],
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    OUTPUT_FILE.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    print("\nExperiment completed!")
    print(f"Results saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
