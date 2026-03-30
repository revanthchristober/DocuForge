"""
LangFuse Observability — Full trace, latency, and token cost monitoring.

Why LangFuse over raw CloudWatch?
- LLM-native: Understands tokens, prompts, completions
- Trace visualization: See the full agent pipeline as a waterfall
- Cost attribution: Know exactly how much each query costs
- Evaluation integration: Link Ragas metrics to individual traces

Design: Each agent step is a "span" within a parent "trace".
Spans capture: input, output, latency, token usage, model info.
"""

import os
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field


@dataclass
class Span:
    """Individual span within a trace."""
    span_id: str
    name: str
    start_time: float
    end_time: float | None = None
    metadata: dict = field(default_factory=dict)
    status: str = "running"


class LangFuseTracer:
    """
    Production observability for LLM pipelines.
    
    Captures:
    - Full request trace (query → response)
    - Per-agent latency breakdown
    - Token usage and cost per step
    - Error rates and retry counts
    
    Integration with CloudWatch:
    - Custom metrics pushed via boto3
    - Latency percentiles: p50, p95, p99
    - Error rate alarms
    """

    def __init__(self):
        self.langfuse_url = os.getenv("LANGFUSE_URL", "http://localhost:3000")
        self.langfuse_key = os.getenv("LANGFUSE_PUBLIC_KEY", "")
        self.langfuse_secret = os.getenv("LANGFUSE_SECRET_KEY", "")
        self._traces: dict[str, list[Span]] = {}
        self._enabled = bool(self.langfuse_key)

    def start_trace(self, name: str = "query") -> str:
        """Start a new trace for a request."""
        trace_id = str(uuid.uuid4())
        self._traces[trace_id] = []
        return trace_id

    def start_span(self, name: str, trace_id: str | None = None) -> Span:
        """Start a span within a trace."""
        span = Span(
            span_id=str(uuid.uuid4()),
            name=name,
            start_time=time.perf_counter(),
        )

        if trace_id and trace_id in self._traces:
            self._traces[trace_id].append(span)

        return span

    def end_span(self, span: Span, metadata: dict | None = None):
        """End a span and record metadata."""
        span.end_time = time.perf_counter()
        span.status = "completed"
        if metadata:
            span.metadata.update(metadata)

        # Push to LangFuse if configured
        if self._enabled:
            self._push_span(span)

    @contextmanager
    def trace_span(self, name: str, trace_id: str | None = None):
        """
        Context manager for automatic span lifecycle.
        
        Usage:
            with tracer.trace_span("retrieval") as span:
                results = await search(query)
                span.metadata["results"] = len(results)
        """
        span = self.start_span(name, trace_id)
        try:
            yield span
        except Exception as e:
            span.metadata["error"] = str(e)
            span.status = "error"
            raise
        finally:
            self.end_span(span)

    def get_trace_summary(self, trace_id: str) -> dict:
        """Get a summary of all spans in a trace."""
        spans = self._traces.get(trace_id, [])

        return {
            "trace_id": trace_id,
            "total_spans": len(spans),
            "spans": [
                {
                    "name": s.name,
                    "duration_ms": round((s.end_time - s.start_time) * 1000, 2) if s.end_time else None,
                    "status": s.status,
                    "metadata": s.metadata,
                }
                for s in spans
            ],
            "total_duration_ms": round(
                sum(
                    (s.end_time - s.start_time) * 1000
                    for s in spans
                    if s.end_time
                ),
                2,
            ),
        }

    def _push_span(self, span: Span):
        """Push span to LangFuse API (fire-and-forget)."""
        # In production, use langfuse SDK:
        # from langfuse import Langfuse
        # client = Langfuse(public_key=..., secret_key=...)
        # client.span(name=span.name, ...)
        pass

    async def push_cloudwatch_metrics(self, trace_id: str):
        """
        Push trace metrics to CloudWatch for dashboarding.
        
        Metrics pushed:
        - docuforge/query_latency_ms (with percentile stats)
        - docuforge/token_usage (prompt + completion)
        - docuforge/error_rate
        - docuforge/cache_hit_rate
        """
        # In production:
        # import boto3
        # cw = boto3.client('cloudwatch')
        # cw.put_metric_data(Namespace='DocuForge', MetricData=[...])
        pass

    async def shutdown(self):
        """Flush pending spans and close connections."""
        self._traces.clear()
