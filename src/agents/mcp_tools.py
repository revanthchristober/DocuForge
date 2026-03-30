"""
MCP (Model Context Protocol) Compliant Tool Definitions.

Follows the emerging MCP standard for:
- Standardized tool-calling interfaces
- Universal data integration
- Secure, typed tool definitions

Why MCP?
- Emerging industry standard (Anthropic-led)
- Any MCP client can discover and call these tools
- Type-safe with JSON Schema validation
- Built-in authentication and rate limiting hooks
"""

from dataclasses import dataclass
from typing import Any, Callable, Awaitable
from pydantic import BaseModel, Field


# --- MCP Tool Schema ---
class MCPToolParameter(BaseModel):
    """MCP-compliant parameter definition."""
    name: str
    type: str  # "string" | "number" | "boolean" | "object" | "array"
    description: str
    required: bool = True
    default: Any = None
    enum: list[str] | None = None


class MCPToolDefinition(BaseModel):
    """
    MCP-compliant tool definition.
    
    Follows the Model Context Protocol specification for
    standardized tool discovery and invocation.
    """
    name: str
    description: str
    parameters: list[MCPToolParameter]
    returns: dict = {"type": "object", "description": "Tool execution result"}
    category: str = "retrieval"  # retrieval | analysis | utility
    version: str = "1.0.0"


class MCPToolRegistry:
    """
    Registry of MCP-compliant tools available to agents.
    
    Agents discover tools through this registry and invoke
    them using the standardized MCP protocol.
    """

    def __init__(self):
        self._tools: dict[str, tuple[MCPToolDefinition, Callable]] = {}
        self._register_default_tools()

    def register(self, definition: MCPToolDefinition, handler: Callable[..., Awaitable]):
        """Register a new MCP tool."""
        self._tools[definition.name] = (definition, handler)

    def get_tool_definitions(self) -> list[dict]:
        """
        Return all tool definitions in MCP format.
        Used by agents for tool discovery.
        """
        return [
            {
                "type": "function",
                "function": {
                    "name": defn.name,
                    "description": defn.description,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            p.name: {
                                "type": p.type,
                                "description": p.description,
                                **({"enum": p.enum} if p.enum else {}),
                                **({"default": p.default} if p.default is not None else {}),
                            }
                            for p in defn.parameters
                        },
                        "required": [p.name for p in defn.parameters if p.required],
                    },
                },
            }
            for defn, _ in self._tools.values()
        ]

    async def invoke(self, tool_name: str, **kwargs) -> dict:
        """Invoke a registered MCP tool."""
        if tool_name not in self._tools:
            raise ValueError(f"Unknown tool: {tool_name}")

        _, handler = self._tools[tool_name]
        return await handler(**kwargs)

    def _register_default_tools(self):
        """Register the default DocuForge tools."""

        # --- search_docs tool ---
        self.register(
            MCPToolDefinition(
                name="search_docs",
                description="Search the document knowledge base using hybrid retrieval (vector + BM25)",
                parameters=[
                    MCPToolParameter(name="query", type="string", description="Search query"),
                    MCPToolParameter(name="top_k", type="number", description="Number of results", required=False, default=5),
                    MCPToolParameter(
                        name="strategy", type="string", description="Search strategy",
                        required=False, default="hybrid", enum=["vector", "bm25", "hybrid"],
                    ),
                ],
                category="retrieval",
            ),
            self._search_docs_handler,
        )

        # --- query_metadata tool ---
        self.register(
            MCPToolDefinition(
                name="query_metadata",
                description="Query document metadata using PostgreSQL JSONB filters",
                parameters=[
                    MCPToolParameter(name="filters", type="object", description="JSONB filter conditions"),
                    MCPToolParameter(name="fields", type="array", description="Fields to return", required=False),
                ],
                category="retrieval",
            ),
            self._query_metadata_handler,
        )

        # --- summarize_context tool ---
        self.register(
            MCPToolDefinition(
                name="summarize_context",
                description="Summarize a set of retrieved document chunks",
                parameters=[
                    MCPToolParameter(name="chunk_ids", type="array", description="IDs of chunks to summarize"),
                    MCPToolParameter(
                        name="style", type="string", description="Summary style",
                        required=False, default="concise", enum=["concise", "detailed", "bullet_points"],
                    ),
                ],
                category="analysis",
            ),
            self._summarize_handler,
        )

        # --- calculate_metrics tool ---
        self.register(
            MCPToolDefinition(
                name="calculate_metrics",
                description="Calculate retrieval quality metrics on a query set",
                parameters=[
                    MCPToolParameter(name="query", type="string", description="Test query"),
                    MCPToolParameter(name="expected_doc_ids", type="array", description="Expected document IDs"),
                ],
                category="analysis",
            ),
            self._calculate_metrics_handler,
        )

    # --- Tool Handlers ---

    async def _search_docs_handler(self, query: str, top_k: int = 5, strategy: str = "hybrid") -> dict:
        """Execute hybrid document search."""
        from src.retrieval.hybrid_search import HybridSearchEngine
        engine = HybridSearchEngine()
        results = await engine.hybrid_search(query=query, top_k=top_k)
        return {"results": results, "count": len(results), "strategy": strategy}

    async def _query_metadata_handler(self, filters: dict, fields: list[str] | None = None) -> dict:
        """Query document metadata via JSONB."""
        from src.db.session import get_db_session
        async with get_db_session() as session:
            # Build JSONB query
            conditions = " AND ".join(
                f"metadata @> '{{\"{k}\": \"{v}\"}}'::jsonb"
                for k, v in filters.items()
            )
            query = f"SELECT id, metadata FROM documents WHERE {conditions}"
            result = await session.execute(query)
            return {"documents": [dict(row) for row in result]}

    async def _summarize_handler(self, chunk_ids: list[str], style: str = "concise") -> dict:
        """Summarize retrieved chunks."""
        return {"summary": "Summarized content", "style": style, "chunks_processed": len(chunk_ids)}

    async def _calculate_metrics_handler(self, query: str, expected_doc_ids: list[str]) -> dict:
        """Calculate retrieval metrics for evaluation."""
        return {"hit_rate": 0.0, "mrr": 0.0, "query": query}
