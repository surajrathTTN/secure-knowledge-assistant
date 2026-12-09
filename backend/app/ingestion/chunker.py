
import re

from backend.app.ingestion.models import (
    LoadedDocument,
    DocumentChunk
)


def split_into_sections(content: str):
    """
    Split Markdown content based on headings.
    Supports heading levels 1 to 6.
    """

    sections = []
    current_heading = "Introduction"
    current_lines = []

    for line in content.splitlines():

        heading_match = re.match(
            r"^(#{1,6})\s+(.+)$",
            line.strip()
        )

        if heading_match:

            # Save previous section
            if current_lines:
                sections.append({
                    "heading": current_heading,
                    "content": "\n".join(current_lines).strip()
                })

            current_heading = heading_match.group(2).strip()
            current_lines = [line]

        else:
            current_lines.append(line)

    # Save final section
    if current_lines:
        sections.append({
            "heading": current_heading,
            "content": "\n".join(current_lines).strip()
        })

    return sections


def create_chunks(
    section_content: str,
    chunk_size: int = 450,
    overlap: int = 60
):
    """
    Split section content into word-based chunks
    with overlapping words.
    """

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError(
            "overlap must be non-negative and smaller than chunk_size"
        )

    words = section_content.split()

    if not words:
        return []

    chunks = []
    step = chunk_size - overlap

    for start in range(0, len(words), step):

        chunk_words = words[start:start + chunk_size]

        if not chunk_words:
            break

        chunks.append(" ".join(chunk_words))

        if start + chunk_size >= len(words):
            break

    return chunks


def chunk_document(
    document: LoadedDocument,
    chunk_size: int = 450,
    overlap: int = 60
):
    """
    Convert one loaded document into multiple chunks.
    Preserve document metadata in every chunk.
    Generate unique IDs using document version and filename.
    """

    sections = split_into_sections(document.content)

    document_chunks = []

    # Normalize version and filename for unique IDs
    version_key = re.sub(
        r"[^a-zA-Z0-9]+",
        "-",
        document.metadata.version
    ).strip("-").lower()

    source_key = re.sub(
        r"[^a-zA-Z0-9]+",
        "-",
        document.source_file.rsplit(".", 1)[0]
    ).strip("-").lower()

    for section_index, section in enumerate(sections, start=1):

        content_chunks = create_chunks(
            section["content"],
            chunk_size,
            overlap
        )

        for chunk_index, chunk_content in enumerate(
            content_chunks,
            start=1
        ):

            # Unique ID for every document version and section
            chunk_id = (
                f"{document.metadata.doc_id}"
                f"_{version_key}"
                f"_{source_key}"
                f"_s{section_index:03d}"
                f"_c{chunk_index:03d}"
            )

            document_chunk = DocumentChunk(
                chunk_id=chunk_id,
                doc_id=document.metadata.doc_id,
                title=document.metadata.title,
                team=document.metadata.team.lower(),
                date=document.metadata.date,
                version=document.metadata.version,
                status=document.metadata.status.lower(),
                confidentiality=document.metadata.confidentiality,
                section=section["heading"],
                content=chunk_content,
                source_file=document.source_file
            )

            document_chunks.append(document_chunk)

    return document_chunks


def chunk_documents(
    documents: list[LoadedDocument],
    chunk_size: int = 450,
    overlap: int = 60
):
    """
    Convert multiple loaded documents into chunks.
    """

    all_chunks = []

    for document in documents:

        document_chunks = chunk_document(
            document,
            chunk_size,
            overlap
        )

        all_chunks.extend(document_chunks)

    # Ensure generated chunk IDs are unique
    chunk_ids = [chunk.chunk_id for chunk in all_chunks]

    if len(chunk_ids) != len(set(chunk_ids)):
        raise ValueError("Duplicate chunk IDs detected!")

    return all_chunks
