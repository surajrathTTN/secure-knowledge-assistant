
from pathlib import Path
from datetime import date, datetime

import yaml

from backend.app.ingestion.models import (
    DocumentMetadata,
    LoadedDocument
)


def load_markdown_file(file_path: Path) -> LoadedDocument:
    """
    Read a Markdown file, extract YAML frontmatter,
    validate metadata and return a LoadedDocument.
    """

    # Read Markdown file
    raw_text = file_path.read_text(encoding="utf-8")

    # Check YAML frontmatter
    if not raw_text.startswith("---"):
        raise ValueError(
            f"Missing YAML frontmatter: {file_path.name}"
        )

    # Separate frontmatter and document content
    parts = raw_text.split("---", 2)

    if len(parts) != 3:
        raise ValueError(
            f"Invalid frontmatter: {file_path.name}"
        )

    # Parse YAML metadata
    metadata_dict = yaml.safe_load(parts[1])

    if not isinstance(metadata_dict, dict):
        raise ValueError(
            f"Invalid metadata: {file_path.name}"
        )

    # Normalize date
    if isinstance(metadata_dict.get("date"), (date, datetime)):
        metadata_dict["date"] = metadata_dict["date"].isoformat()

    # Normalize version
    if "version" in metadata_dict:
        metadata_dict["version"] = str(metadata_dict["version"])

    # Validate metadata using Pydantic
    metadata = DocumentMetadata(**metadata_dict)

    # Extract document content
    content = parts[2].strip()

    if not content:
        raise ValueError(
            f"Empty document: {file_path.name}"
        )

    # Return structured document
    return LoadedDocument(
        metadata=metadata,
        content=content,
        source_file=file_path.name
    )


def load_all_documents(folder: str) -> list[LoadedDocument]:
    """
    Load all Markdown documents from a directory.
    """

    folder_path = Path(folder)

    if not folder_path.exists():
        raise FileNotFoundError(
            f"Documents folder not found: {folder_path}"
        )

    if not folder_path.is_dir():
        raise NotADirectoryError(
            f"Not a directory: {folder_path}"
        )

    documents = []

    # Read all Markdown files
    for file_path in sorted(folder_path.glob("*.md")):
        document = load_markdown_file(file_path)
        documents.append(document)

    print(f"Successfully loaded {len(documents)} documents.")

    return documents
