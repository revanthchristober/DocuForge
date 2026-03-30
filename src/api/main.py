"""
DocuForge - FastAPI Async Gateway
Production-grade API with SSE streaming, rate limiting, and structured error handling.
"""

import asyncio
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from src.db.session import get_db_session, init_db
from src.agents.orchestrator import AgentOrchestrator
from src.retrieval.hybrid_search import HybridSearchEngine
from src.ingestion.pipeline import IngestionPipeline
from src.evaluation.ragas_eval import RAGEvaluator
from src.observability.langfuse_tracer import LangFuseTracer
from src.api.middleware import RateLimitMiddleware, RequestTimingMiddleware
from src.api.dependencies import get_orchestrator, get_search_engine, get_evaluator


# --- Lifespan: Initialize resources once ---
@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator:
    """Manage application lifecycle - DB pool, models, caches."""
    await init_db()
    tracer = LangFuseTracer()
    app.state.tracer = tracer
    yield
    await tracer.shutdown()


app = FastAPI(
    title="DocuForge",
    description="Production-Grade RAG Engine with Agent Orchestration",
    version="1.0.0",
    lifespan=lifespan,
)

# --- Middleware Stack ---
app.add_middleware(RequestTimingMiddleware)
app.add_middleware(RateLimitMiddleware, max_requests=100, window_seconds=60)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --- Request/Response Models ---
class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)
    chunking_strategy: str = Field(default="semantic", pattern="^(semantic|recursive|fixed)$")
    rerank: bool = Field(default=True)
    filters: dict | None = Field(default=None, description="Metadata filters (JSONB)")


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict]
    agent_trace: dict
    latency_ms: float
    token_usage: dict


class EvalRequest(BaseModel):
    test_queries: list[str]
    ground_truth: list[str]
    top_k: int = Field(default=5)


class EvalResponse(BaseModel):
    hit_rate: float
    mrr: float
    faithfulness: float
    answer_relevancy: float
    detailed_results: list[dict]


class IngestResponse(BaseModel):
    document_id: str
    chunks_created: int
    chunking_strategy: str
    processing_time_ms: float


# --- Health Check ---
@app.get("/api/v1/health")
async def health_check():
    """Health check with DB connectivity verification."""
    try:
        async with get_db_session() as session:
            await session.execute("SELECT 1")
        return {"status": "healthy", "db": "connected", "timestamp": time.time()}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Unhealthy: {str(e)}")


# --- Query Endpoint (Synchronous Response) ---
@app.post("/api/v1/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator),
):
    """
    Execute a RAG query through the full agent pipeline.
    QueryRouter → RetrieverAgent → RerankerAgent → SynthesizerAgent
    """
    start = time.perf_counter()

    result = await orchestrator.run(
        query=request.query,
        top_k=request.top_k,
        rerank=request.rerank,
        filters=request.filters,
        chunking_strategy=request.chunking_strategy,
    )

    latency = (time.perf_counter() - start) * 1000

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        agent_trace=result["trace"],
        latency_ms=round(latency, 2),
        token_usage=result["token_usage"],
    )


# --- Streaming Query Endpoint (SSE) ---
@app.post("/api/v1/query/stream")
async def query_stream(
    request: QueryRequest,
    orchestrator: AgentOrchestrator = Depends(get_orchestrator),
):
    """
    Stream RAG response using Server-Sent Events.
    Uses Python generators for memory-efficient streaming.
    """

    async def event_generator() -> AsyncGenerator[str, None]:
        """SSE event generator - yields chunks as they arrive."""
        try:
            async for chunk in orchestrator.stream(
                query=request.query,
                top_k=request.top_k,
                rerank=request.rerank,
                filters=request.filters,
            ):
                # SSE format: data: {json}\n\n
                yield f"data: {chunk.model_dump_json()}\n\n"

            # Send completion event
            yield 'data: {"type": "done"}\n\n'

        except asyncio.CancelledError:
            # Client disconnected - clean up gracefully
            yield 'data: {"type": "cancelled"}\n\n'
        except Exception as e:
            yield f'data: {{"type": "error", "message": "{str(e)}"}}\n\n'

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # Disable nginx buffering
        },
    )


# --- Document Ingestion ---
@app.post("/api/v1/ingest", response_model=IngestResponse)
async def ingest_document(
    files: list[UploadFile] = File(...),
    chunking_strategy: str = "semantic",
):
    """
    Ingest documents with configurable chunking strategy.
    Uses multiprocessing for CPU-bound parsing tasks.
    """
    pipeline = IngestionPipeline(strategy=chunking_strategy)
    start = time.perf_counter()

    result = await pipeline.process(files)

    processing_time = (time.perf_counter() - start) * 1000

    return IngestResponse(
        document_id=result["document_id"],
        chunks_created=result["chunks_created"],
        chunking_strategy=chunking_strategy,
        processing_time_ms=round(processing_time, 2),
    )


# --- Evaluation Endpoint ---
@app.post("/api/v1/evaluate", response_model=EvalResponse)
async def evaluate(
    request: EvalRequest,
    evaluator: RAGEvaluator = Depends(get_evaluator),
):
    """
    Run Ragas evaluation suite on the RAG pipeline.
    Returns Hit Rate, MRR, Faithfulness, and Answer Relevancy.
    """
    results = await evaluator.evaluate(
        queries=request.test_queries,
        ground_truths=request.ground_truth,
        top_k=request.top_k,
    )

    return EvalResponse(**results)


# --- Benchmark Endpoint ---
@app.post("/api/v1/benchmark")
async def benchmark_chunking(
    queries: list[str],
    document_ids: list[str] | None = None,
):
    """
    Compare chunking strategies head-to-head.
    Returns metrics for semantic vs recursive vs fixed-size.
    """
    evaluator = RAGEvaluator()
    results = {}

    for strategy in ["semantic", "recursive", "fixed"]:
        metrics = await evaluator.evaluate_with_strategy(
            queries=queries,
            strategy=strategy,
            document_ids=document_ids,
        )
        results[strategy] = metrics

    return {
        "comparison": results,
        "recommendation": max(results, key=lambda k: results[k]["mrr"]),
    }
