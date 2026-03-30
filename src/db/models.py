"""
Database Models — PostgreSQL + pgvector.

Schema designed for:
- HNSW indexing on vector columns (ANN search)
- JSONB metadata for flexible filtering
- Proper indexing for both read and write performance

EXPLAIN ANALYZE considerations:
- HNSW index: ef_search=40 for queries, ef_construction=64 for builds
- GIN index on metadata JSONB for containment queries
- B-tree on created_at for time-range filtering
"""

from datetime import datetime
from uuid import uuid4

from sqlalchemy import Column, String, Text, DateTime, Index, text
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import DeclarativeBase
from pgvector.sqlalchemy import Vector


class Base(DeclarativeBase):
    pass


class Document(Base):
    """Source document record."""
    __tablename__ = "documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    filename = Column(String(500), nullable=False)
    file_type = Column(String(50), nullable=False)  # pdf, docx, txt
    doc_metadata = Column("metadata", JSONB, default={})
    created_at = Column(DateTime, default=datetime.utcnow)
    chunk_count = Column(String(10), default="0")

    __table_args__ = (
        Index("idx_documents_created", "created_at"),
        Index("idx_documents_metadata", "metadata", postgresql_using="gin"),
    )


class DocumentChunk(Base):
    """
    Individual chunk of a document with embedding vector.
    
    Index strategy:
    - HNSW on embedding: Fast ANN search (O(log n) queries)
      - ef_construction=64: Build quality (higher = better recall, slower build)
      - m=16: Max connections per node (higher = better recall, more memory)
    - GIN on metadata: JSONB containment queries (@> operator)
    - B-tree on document_id: Foreign key lookups
    
    Why HNSW over IVFFlat?
    - HNSW: O(log n) queries, no training step, better recall at same speed
    - IVFFlat: Requires periodic retraining as data grows, lower recall
    - HNSW memory: ~1.5x IVFFlat (acceptable trade-off for production)
    """
    __tablename__ = "document_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid4)
    document_id = Column(UUID(as_uuid=True), nullable=False, index=True)
    content = Column(Text, nullable=False)
    embedding = Column(Vector(384))  # all-MiniLM-L6-v2 = 384 dimensions
    chunk_metadata = Column("metadata", JSONB, default={})
    chunk_index = Column(String(10), default="0")
    chunking_strategy = Column(String(50), default="semantic")
    created_at = Column(DateTime, default=datetime.utcnow)

    __table_args__ = (
        # HNSW index for vector similarity search
        Index(
            "idx_chunks_embedding_hnsw",
            "embedding",
            postgresql_using="hnsw",
            postgresql_with={"m": 16, "ef_construction": 64},
            postgresql_ops={"embedding": "vector_cosine_ops"},
        ),
        # GIN index for JSONB metadata filtering
        Index("idx_chunks_metadata", "metadata", postgresql_using="gin"),
        # Composite index for filtered vector search
        Index("idx_chunks_doc_strategy", "document_id", "chunking_strategy"),
    )


# --- SQL for manual index creation (reference) ---
CREATE_INDEXES_SQL = """
-- Enable pgvector extension
CREATE EXTENSION IF NOT EXISTS vector;

-- HNSW index for cosine similarity search
-- ef_construction: Higher = better recall during build, slower inserts
-- m: Number of bi-directional links, higher = better recall, more memory
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
ON document_chunks
USING hnsw (embedding vector_cosine_ops)
WITH (m = 16, ef_construction = 64);

-- GIN index for JSONB metadata containment queries
-- Enables: WHERE metadata @> '{"department": "engineering"}'::jsonb
CREATE INDEX IF NOT EXISTS idx_chunks_metadata
ON document_chunks
USING gin (metadata);

-- Set HNSW search parameters for queries
-- ef_search: Higher = better recall during search, slower queries
SET hnsw.ef_search = 40;

-- Example EXPLAIN ANALYZE for vector search:
-- EXPLAIN ANALYZE
-- SELECT id, content, embedding <=> '[0.1, 0.2, ...]'::vector AS distance
-- FROM document_chunks
-- WHERE metadata @> '{"file_type": "pdf"}'::jsonb
-- ORDER BY embedding <=> '[0.1, 0.2, ...]'::vector
-- LIMIT 5;
--
-- Expected plan:
--   Index Scan using idx_chunks_embedding_hnsw
--   Filter: metadata @> '{"file_type": "pdf"}'::jsonb
--   Execution Time: ~15ms (1M chunks)
"""
