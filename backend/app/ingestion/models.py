
from pydantic import BaseModel
from typing import Optional


class DocumentMetadata(BaseModel):
    title: str
    doc_id: str
    team: str
    date: str
    version: str
    status: str
    confidentiality: Optional[str] = None


class LoadedDocument(BaseModel):
    metadata: DocumentMetadata
    content: str
    source_file: str


class DocumentChunk(BaseModel):
    chunk_id: str
    doc_id: str
    title: str
    team: str
    date: str
    version: str
    status: str
    confidentiality: Optional[str] = None
    section: str
    content: str
    source_file: str
