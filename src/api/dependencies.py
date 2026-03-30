"""
FastAPI dependency injection.
Uses Python's generator pattern for resource lifecycle management.
"""

from typing import AsyncGenerator
from src.agents.orchestrator import AgentOrchestrator
from src.retrieval.hybrid_search import HybridSearchEngine
from src.evaluation.ragas_eval import RAGEvaluator
from src.db.session import get_db_session


async def get_orchestrator() -> AsyncGenerator[AgentOrchestrator, None]:
    """Yield an orchestrator instance with DB session."""
    async with get_db_session() as session:
        engine = HybridSearchEngine(session=session)
        orchestrator = AgentOrchestrator(search_engine=engine, session=session)
        yield orchestrator


async def get_search_engine() -> AsyncGenerator[HybridSearchEngine, None]:
    """Yield a search engine with managed DB session."""
    async with get_db_session() as session:
        yield HybridSearchEngine(session=session)


async def get_evaluator() -> RAGEvaluator:
    """Evaluator doesn't hold DB connections - safe to reuse."""
    return RAGEvaluator()
