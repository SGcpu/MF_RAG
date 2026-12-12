from typing import Literal
from pydantic import BaseModel, Field

DocType = Literal["SID", "FACTSHEET"]


class ParentChunkRecord(BaseModel):
    """Full page or section stored intact for table-safe LLM context."""

    id: int | None = None
    source_file: str
    doc_type: DocType
    scheme_name: str
    page_number: int = Field(ge=1)
    section_title: str | None = None
    content: str
    file_hash: str


class ChildChunkRecord(BaseModel):
    """Focused child chunk used for HNSW vector + GIN FTS retrieval."""

    id: int | None = None
    parent_id: int
    doc_type: DocType
    scheme_name: str
    page_number: int = Field(ge=1)
    chunk_index: int = Field(ge=0)
    contextual_content: str


class Citation(BaseModel):
    """Verifiable source citation pointing to an ingested PDF page."""

    source_file: str
    doc_type: DocType
    scheme_name: str
    page_number: int = Field(ge=1)


class RetrievalResult(BaseModel):
    """Parent-expanded and cross-encoder-reranked retrieval hit."""

    parent_id: int
    source_file: str
    doc_type: DocType
    scheme_name: str
    page_number: int = Field(ge=1)
    section_title: str | None = None
    content: str
    rrf_score: float
    rerank_score: float


class VerificationResult(BaseModel):
    """Structured output from the post-generation groundedness verifier."""

    is_valid: bool
    missing_citations: list[str] = Field(default_factory=list)
    ungrounded_claims: list[str] = Field(default_factory=list)
    feedback: str = ""
