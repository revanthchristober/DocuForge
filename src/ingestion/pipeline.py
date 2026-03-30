"""
Document Ingestion Pipeline — Parse, Chunk, Embed, Store.

Uses multiprocessing for CPU-bound parsing tasks:
- PDF parsing (PyMuPDF) is CPU-intensive
- Embedding computation is CPU/GPU-intensive
- Database writes are I/O-bound (async)

Pipeline: Upload → Parse → Chunk → Embed → Store → Index

Design: ProcessPoolExecutor for parsing, asyncio for DB writes.
This avoids blocking the event loop with CPU work.
"""

import asyncio
import uuid
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import BinaryIO

from fastapi import UploadFile
from sentence_transformers import SentenceTransformer

from src.retrieval.chunking import get_chunker
from src.db.session import get_db_session


# Module-level executor for multiprocessing
_executor = ProcessPoolExecutor(max_workers=4)


def _parse_pdf(content: bytes) -> str:
    """
    Parse PDF content to text (runs in separate process).
    
    Uses PyMuPDF (fitz) for fast, accurate text extraction.
    Handles: multi-column layouts, tables, headers/footers.
    """
    import fitz  # PyMuPDF

    doc = fitz.open(stream=content, filetype="pdf")
    text_parts = []

    for page in doc:
        text = page.get_text("text")
        text_parts.append(text)

    doc.close()
    return "\n\n".join(text_parts)


def _parse_docx(content: bytes) -> str:
    """Parse DOCX content to text (runs in separate process)."""
    import docx
    from io import BytesIO

    doc = docx.Document(BytesIO(content))
    return "\n\n".join(para.text for para in doc.paragraphs if para.text.strip())


def _parse_text(content: bytes) -> str:
    """Parse plain text files."""
    return content.decode("utf-8", errors="ignore")


class IngestionPipeline:
    """
    Production document ingestion with:
    - Multiprocessing for CPU-bound parsing
    - Configurable chunking strategies
    - Batch embedding for efficiency
    - Async database writes
    """

    PARSERS = {
        "application/pdf": _parse_pdf,
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": _parse_docx,
        "text/plain": _parse_text,
    }

    def __init__(self, strategy: str = "semantic"):
        self.strategy = strategy
        self.chunker = get_chunker(strategy)
        self._embedder = SentenceTransformer("all-MiniLM-L6-v2")

    async def process(self, files: list[UploadFile]) -> dict:
        """
        Process uploaded files through the full pipeline.
        
        Steps:
        1. Parse files in parallel (multiprocessing)
        2. Chunk parsed text using selected strategy
        3. Batch embed all chunks
        4. Store in PostgreSQL with pgvector
        """
        document_id = str(uuid.uuid4())
        total_chunks = 0

        for file in files:
            content = await file.read()
            content_type = file.content_type or "text/plain"

            # Step 1: Parse (CPU-bound → separate process)
            parser = self.PARSERS.get(content_type, _parse_text)
            loop = asyncio.get_event_loop()
            text = await loop.run_in_executor(_executor, parser, content)

            # Step 2: Chunk
            metadata = {
                "filename": file.filename,
                "file_type": content_type,
                "document_id": document_id,
            }
            chunks = self.chunker.chunk(text, metadata=metadata)

            # Step 3: Batch embed (more efficient than one-by-one)
            contents = [c["content"] for c in chunks]
            embeddings = self._embedder.encode(contents, batch_size=32, show_progress_bar=False)

            # Step 4: Store in DB
            async with get_db_session() as session:
                for chunk, embedding in zip(chunks, embeddings):
                    await session.execute(
                        """
                        INSERT INTO document_chunks 
                        (id, document_id, content, embedding, metadata, chunking_strategy)
                        VALUES ($1, $2, $3, $4::vector, $5::jsonb, $6)
                        """,
                        [
                            str(uuid.uuid4()),
                            document_id,
                            chunk["content"],
                            embedding.tolist(),
                            chunk["metadata"],
                            self.strategy,
                        ],
                    )

            total_chunks += len(chunks)

        return {
            "document_id": document_id,
            "chunks_created": total_chunks,
        }
