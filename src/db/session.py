"""
Async database session management.

Uses context managers for proper resource lifecycle:
- Connection pool managed by SQLAlchemy async engine
- Sessions are scoped per-request via FastAPI dependencies
- Automatic rollback on exceptions, commit on success
"""

import os
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from src.db.models import Base

DATABASE_URL = os.getenv(
    "DATABASE_URL",
    "postgresql+asyncpg://docuforge:docuforge@localhost:5432/docuforge",
)

# Connection pool configuration
engine = create_async_engine(
    DATABASE_URL,
    pool_size=20,          # Max persistent connections
    max_overflow=10,       # Extra connections under load
    pool_timeout=30,       # Wait time for connection from pool
    pool_recycle=3600,     # Recycle connections after 1 hour
    echo=False,            # Set True for SQL logging in dev
)

async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def init_db():
    """Initialize database schema and extensions."""
    async with engine.begin() as conn:
        # Enable pgvector extension
        await conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        await conn.run_sync(Base.metadata.create_all)


@asynccontextmanager
async def get_db_session() -> AsyncGenerator[AsyncSession, None]:
    """
    Async context manager for database sessions.
    
    Guarantees:
    - Session is committed on successful exit
    - Session is rolled back on exception
    - Connection is returned to pool on exit
    
    Usage:
        async with get_db_session() as session:
            result = await session.execute(query)
    """
    session = async_session()
    try:
        yield session
        await session.commit()
    except Exception:
        await session.rollback()
        raise
    finally:
        await session.close()
