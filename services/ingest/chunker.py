"""
Document chunker for Pythia ingest pipeline.

Uses RecursiveCharacterTextSplitter with 512-token chunks and 64-token overlap.
Preserves source URL and heading metadata for each chunk.
"""

from __future__ import annotations

import hashlib
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    """A single document chunk with embedding-ready text and metadata."""

    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.id:
            self.id = _make_chunk_id(self.text, self.metadata.get("source", ""))


def _make_chunk_id(text: str, source: str) -> str:
    """Deterministic chunk ID based on content hash for idempotent upserts."""
    content = f"{source}:{text}"
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:32]


def _estimate_token_count(text: str) -> int:
    """Rough token count estimate: ~4 chars per token (GPT/Claude tokenizer average)."""
    return max(1, len(text) // 4)


# RecursiveCharacterTextSplitter uses character-level splits but we target 512 tokens.
# Approx: 512 tokens * 4 chars/token = 2048 chars; overlap: 64 tokens * 4 = 256 chars.
_CHUNK_SIZE_CHARS = 2048
_CHUNK_OVERLAP_CHARS = 256

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=_CHUNK_SIZE_CHARS,
    chunk_overlap=_CHUNK_OVERLAP_CHARS,
    separators=["\n\n", "\n", ". ", " ", ""],
    keep_separator=True,
    length_function=len,
    is_separator_regex=False,
)


def chunk_text(
    text: str,
    source: str = "",
    heading: str = "",
    page: int = 0,
    extra_metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """
    Split a single document text into Chunk objects.

    Args:
        text: Raw document text content.
        source: Source URL or file path.
        heading: Section heading for context.
        page: Page number (0-indexed).
        extra_metadata: Additional metadata fields to attach.

    Returns:
        List of Chunk objects with deterministic IDs.
    """
    if not text or not text.strip():
        return []

    raw_chunks = _splitter.split_text(text)
    chunks: list[Chunk] = []

    for i, chunk_text_content in enumerate(raw_chunks):
        if not chunk_text_content.strip():
            continue

        metadata: dict[str, Any] = {
            "source": source,
            "heading": heading,
            "page": page,
            "chunk_index": i,
            "char_count": len(chunk_text_content),
            "token_estimate": _estimate_token_count(chunk_text_content),
        }

        if extra_metadata:
            metadata.update(extra_metadata)

        chunk_id = _make_chunk_id(chunk_text_content, source)

        chunks.append(
            Chunk(
                id=chunk_id,
                text=chunk_text_content,
                metadata=metadata,
            )
        )

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
) -> list[Chunk]:
    """
    Chunk a list of document dicts.

    Each document dict should contain:
        - "text" (str): document content
        - "source" (str): source URL or path
        - "heading" (str, optional): section heading
        - "page" (int, optional): page number
        - "metadata" (dict, optional): additional metadata

    Args:
        documents: List of document dicts.

    Returns:
        Flat list of all Chunk objects across all documents.
    """
    all_chunks: list[Chunk] = []

    for doc in documents:
        text = doc.get("text", "")
        source = doc.get("source", "")
        heading = doc.get("heading", "")
        page = doc.get("page", 0)
        extra = doc.get("metadata", {})

        doc_chunks = chunk_text(
            text=text,
            source=source,
            heading=heading,
            page=page,
            extra_metadata=extra,
        )
        all_chunks.extend(doc_chunks)

    return all_chunks


def chunk_file(
    file_path: str | Path,
    source_override: str | None = None,
    heading: str = "",
    extra_metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    """
    Read a text file and chunk it.

    Args:
        file_path: Path to the text file.
        source_override: Override the source metadata (defaults to file path).
        heading: Section heading.
        extra_metadata: Additional metadata.

    Returns:
        List of Chunk objects.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    text = path.read_text(encoding="utf-8", errors="replace")
    source = source_override or str(path.resolve())

    return chunk_text(
        text=text,
        source=source,
        heading=heading or path.stem,
        extra_metadata=extra_metadata,
    )
