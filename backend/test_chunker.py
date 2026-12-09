
from pathlib import Path

import pytest

from backend.app.ingestion.loader import load_all_documents
from backend.app.ingestion.chunker import chunk_documents


BASE_DIR = Path(__file__).resolve().parent.parent
DOCUMENTS_DIR = BASE_DIR / "data" / "documents"


@pytest.fixture(scope="module")
def chunks():
    documents = load_all_documents(str(DOCUMENTS_DIR))

    assert len(documents) == 12

    return chunk_documents(
        documents,
        chunk_size=450,
        overlap=60
    )


def test_chunks_generated_successfully(chunks):
    assert len(chunks) > 12


def test_hr_and_finance_metadata_preserved(chunks):
    hr_chunks = [c for c in chunks if c.team == "hr"]
    finance_chunks = [c for c in chunks if c.team == "finance"]

    assert hr_chunks
    assert finance_chunks


def test_salary_bands_belongs_to_hr(chunks):
    salary_chunks = [
        c for c in chunks
        if c.source_file == "hr_salary_bands.md"
    ]

    assert salary_chunks
    assert all(c.team == "hr" for c in salary_chunks)


def test_finance_audit_belongs_to_finance(chunks):
    finance_audit_chunks = [
        c for c in chunks
        if c.source_file == "finance_audit_checklist.md"
    ]

    assert finance_audit_chunks
    assert all(c.team == "finance" for c in finance_audit_chunks)


def test_superseded_leave_policy_v1_preserved(chunks):
    leave_chunks = [
        c for c in chunks
        if c.title == "Leave Policy"
    ]

    assert any(
        c.version == "1.0" and "superseded" in c.status.lower()
        for c in leave_chunks
    )


def test_current_leave_policy_v2_preserved(chunks):
    leave_chunks = [
        c for c in chunks
        if c.title == "Leave Policy"
    ]

    assert any(
        c.version == "2.0" and c.status == "current"
        for c in leave_chunks
    )
