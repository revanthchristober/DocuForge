"""
Configurable LLM Client — supports OpenAI, vLLM (local), and Anthropic.

Design Decision: Provider abstraction layer allows swapping LLMs
without changing agent code. Essential for enterprise deployments
where data residency may require self-hosted models.
"""

import os
from typing import AsyncGenerator

import httpx
from pydantic import BaseModel


class LLMResponse(BaseModel):
    content: str
    usage: dict


class LLMClient:
    """
    Unified LLM client supporting multiple providers.
    
    Why this abstraction?
    - Enterprise clients may require on-prem inference (vLLM)
    - Cost optimization: route simple queries to smaller models
    - A/B testing between providers without code changes
    """

    def __init__(self, provider: str | None = None):
        self.provider = provider or os.getenv("LLM_PROVIDER", "openai")
        self.base_url = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
        self.api_key = os.getenv("LLM_API_KEY", "")
        self.model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        self._client = httpx.AsyncClient(timeout=60.0)

    async def generate(self, system: str, user: str, temperature: float = 0.1) -> dict:
        """Generate a completion from the configured LLM provider."""
        if self.provider == "openai" or self.provider == "vllm":
            return await self._openai_compatible(system, user, temperature)
        elif self.provider == "anthropic":
            return await self._anthropic(system, user, temperature)
        else:
            raise ValueError(f"Unknown provider: {self.provider}")

    async def _openai_compatible(self, system: str, user: str, temperature: float) -> dict:
        """
        OpenAI-compatible API (works with OpenAI, vLLM, LMStudio, Ollama).
        
        vLLM serves the same API format, so switching to self-hosted
        only requires changing LLM_BASE_URL to http://localhost:8000/v1
        """
        response = await self._client.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "temperature": temperature,
                "max_tokens": 2048,
            },
        )
        response.raise_for_status()
        data = response.json()

        return {
            "content": data["choices"][0]["message"]["content"],
            "usage": data.get("usage", {}),
        }

    async def _anthropic(self, system: str, user: str, temperature: float) -> dict:
        """Anthropic Claude API."""
        response = await self._client.post(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": self.api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            json={
                "model": self.model,
                "max_tokens": 2048,
                "system": system,
                "messages": [{"role": "user", "content": user}],
                "temperature": temperature,
            },
        )
        response.raise_for_status()
        data = response.json()

        return {
            "content": data["content"][0]["text"],
            "usage": data.get("usage", {}),
        }

    async def stream_generate(self, system: str, user: str) -> AsyncGenerator[str, None]:
        """Stream tokens for SSE responses."""
        async with self._client.stream(
            "POST",
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": True,
            },
        ) as response:
            async for line in response.aiter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    import json
                    chunk = json.loads(line[6:])
                    delta = chunk["choices"][0].get("delta", {})
                    if "content" in delta:
                        yield delta["content"]

    async def close(self):
        await self._client.aclose()
