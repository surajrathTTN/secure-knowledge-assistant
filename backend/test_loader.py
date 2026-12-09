
from pathlib import Path

from backend.app.ingestion.loader import load_all_documents


BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"


def test_load_all_documents():
    documents = load_all_documents(str(DOCUMENTS_DIR))

    assert len(documents) == 12


def test_document_metadata():
    documents = load_all_documents(str(DOCUMENTS_DIR))

    assert documents

    for document in documents:
        assert document.metadata.title
        assert document.metadata.team
        assert document.metadata.version
        assert document.metadata.status
        assert document.source_file


def test_salary_bands_belongs_to_hr():
    documents = load_all_documents(str(DOCUMENTS_DIR))

    salary_documents = [
        document for document in documents
        if "salary" in document.metadata.title.lower()
    ]

    assert salary_documents
    assert all(
        document.metadata.team == "hr"
        for document in salary_documents
    )


def test_leave_policy_versions():
    documents = load_all_documents(str(DOCUMENTS_DIR))

    leave_documents = [
        document for document in documents
        if document.metadata.title == "Leave Policy"
    ]

    versions = {
        document.metadata.version
        for document in leave_documents
    }

    assert "1.0" in versions
    assert "2.0" in versions
