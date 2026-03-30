"""
Production middleware: Rate limiting + Request timing.
Demonstrates decorators, context managers, and async patterns.
"""

import time
import asyncio
from collections import defaultdict
from functools import wraps
from typing import Callable

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Token bucket rate limiter with per-IP tracking.
    
    Why token bucket over sliding window?
    - Allows burst traffic (useful for batch queries)
    - O(1) memory per client vs O(n) for sliding window
    - Configurable burst size independent of rate
    """

    def __init__(self, app, max_requests: int = 100, window_seconds: int = 60):
        super().__init__(app)
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._buckets: dict[str, list] = defaultdict(lambda: [max_requests, time.time()])
        self._lock = asyncio.Lock()

    async def dispatch(self, request: Request, call_next):
        client_ip = request.client.host if request.client else "unknown"

        async with self._lock:
            tokens, last_refill = self._buckets[client_ip]

            # Refill tokens based on elapsed time
            now = time.time()
            elapsed = now - last_refill
            refill = int(elapsed * (self.max_requests / self.window_seconds))

            if refill > 0:
                tokens = min(self.max_requests, tokens + refill)
                last_refill = now

            if tokens <= 0:
                return JSONResponse(
                    status_code=429,
                    content={
                        "error": "Rate limit exceeded",
                        "retry_after_seconds": self.window_seconds,
                    },
                    headers={"Retry-After": str(self.window_seconds)},
                )

            self._buckets[client_ip] = [tokens - 1, last_refill]

        response = await call_next(request)
        response.headers["X-RateLimit-Remaining"] = str(tokens - 1)
        response.headers["X-RateLimit-Limit"] = str(self.max_requests)
        return response


class RequestTimingMiddleware(BaseHTTPMiddleware):
    """
    Adds server timing headers for observability.
    Integrates with CloudWatch custom metrics.
    """

    async def dispatch(self, request: Request, call_next):
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = (time.perf_counter() - start) * 1000

        response.headers["X-Response-Time-Ms"] = f"{duration_ms:.2f}"
        response.headers["Server-Timing"] = f"total;dur={duration_ms:.2f}"

        return response


# --- Decorator Patterns ---

def retry_with_backoff(max_retries: int = 3, base_delay: float = 1.0):
    """
    Decorator for retrying async functions with exponential backoff.
    Used for LLM API calls that may fail transiently.
    
    Design decision: Exponential backoff with jitter prevents
    thundering herd on shared LLM endpoints.
    """
    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            for attempt in range(max_retries):
                try:
                    return await func(*args, **kwargs)
                except Exception as e:
                    last_exception = e
                    if attempt < max_retries - 1:
                        delay = base_delay * (2 ** attempt)
                        # Add jitter to prevent thundering herd
                        jitter = delay * 0.1 * (asyncio.get_event_loop().time() % 1)
                        await asyncio.sleep(delay + jitter)
            raise last_exception
        return wrapper
    return decorator


def cache_response(ttl_seconds: int = 300):
    """
    Simple in-memory cache decorator for repeated queries.
    
    Why not Redis? For single-instance deployments, in-memory
    avoids network overhead. Redis becomes necessary at 2+ instances.
    """
    _cache: dict[str, tuple[float, any]] = {}

    def decorator(func: Callable):
        @wraps(func)
        async def wrapper(*args, **kwargs):
            # Create cache key from function args
            key = f"{func.__name__}:{hash(str(args) + str(kwargs))}"
            
            now = time.time()
            if key in _cache:
                cached_time, cached_result = _cache[key]
                if now - cached_time < ttl_seconds:
                    return cached_result

            result = await func(*args, **kwargs)
            _cache[key] = (now, result)
            return result
        return wrapper
    return decorator
