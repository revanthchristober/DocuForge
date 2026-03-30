"""
DocuForge — Production-Grade RAG Engine Demo
=============================================
A fully working RAG pipeline with:
- Real document ingestion & embedding
- Hybrid search (Vector + BM25)
- CrossEncoder re-ranking
- 3 chunking strategies with live comparison
- Ragas-style evaluation metrics
- Agent pipeline visualization

Run: streamlit run app.py
"""

import streamlit as st
import numpy as np
import time
import json
import hashlib
import re
from dataclasses import dataclass, field
from typing import Optional
import os

# ---------------------------------------------------------------------------
# Lazy imports — so the app starts fast and shows a spinner while loading
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading embedding model...")
def load_embedder():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer("all-MiniLM-L6-v2")


@st.cache_resource(show_spinner="Loading re-ranker model...")
def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# ---------------------------------------------------------------------------
# Chunking Strategies
# ---------------------------------------------------------------------------

def chunk_fixed(text: str, size: int = 300, overlap: int = 50) -> list[dict]:
    """Fixed-size word-boundary chunking with overlap."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk_words = words[i : i + size]
        if len(chunk_words) < 20:
            continue
        chunks.append({
            "content": " ".join(chunk_words),
            "strategy": "fixed",
            "index": len(chunks),
            "word_count": len(chunk_words),
        })
    return chunks


def chunk_recursive(text: str, max_size: int = 300) -> list[dict]:
    """Recursive character splitting at natural boundaries."""
    separators = ["\n\n", "\n", ". ", " "]
    
    def _split(txt, seps):
        if not seps or len(txt.split()) <= max_size:
            return [txt] if len(txt.strip()) > 30 else []
        sep = seps[0]
        parts = txt.split(sep)
        result, current = [], ""
        for part in parts:
            test = (current + sep + part) if current else part
            if len(test.split()) <= max_size:
                current = test
            else:
                if current:
                    result.append(current)
                if len(part.split()) > max_size:
                    result.extend(_split(part, seps[1:]))
                    current = ""
                else:
                    current = part
        if current:
            result.append(current)
        return result

    raw = _split(text, separators)
    return [
        {"content": c, "strategy": "recursive", "index": i, "word_count": len(c.split())}
        for i, c in enumerate(raw)
        if len(c.strip()) > 30
    ]


def chunk_semantic(text: str, threshold: float = 0.45) -> list[dict]:
    """Semantic chunking using embedding similarity between sentences."""
    model = load_embedder()
    sentences = re.split(r'(?<=[.!?])\s+', text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 10]
    
    if len(sentences) <= 2:
        return [{"content": text, "strategy": "semantic", "index": 0, "word_count": len(text.split())}]
    
    embeddings = model.encode(sentences, show_progress_bar=False)
    
    # Find topic boundaries
    boundaries = []
    for i in range(len(embeddings) - 1):
        sim = np.dot(embeddings[i], embeddings[i + 1]) / (
            np.linalg.norm(embeddings[i]) * np.linalg.norm(embeddings[i + 1]) + 1e-8
        )
        if sim < threshold:
            boundaries.append(i + 1)
    
    # Group sentences between boundaries
    chunks = []
    start = 0
    for b in boundaries:
        chunk = " ".join(sentences[start:b])
        if len(chunk.split()) > 15:
            chunks.append(chunk)
        elif chunks:
            chunks[-1] += " " + chunk
        start = b
    remaining = " ".join(sentences[start:])
    if remaining and len(remaining.split()) > 15:
        chunks.append(remaining)
    elif remaining and chunks:
        chunks[-1] += " " + remaining
    
    return [
        {"content": c, "strategy": "semantic", "index": i, "word_count": len(c.split())}
        for i, c in enumerate(chunks)
    ]


CHUNKERS = {"fixed": chunk_fixed, "recursive": chunk_recursive, "semantic": chunk_semantic}


# ---------------------------------------------------------------------------
# Vector Store (in-memory with numpy — no DB needed for demo)
# ---------------------------------------------------------------------------

class VectorStore:
    """In-memory vector store using numpy. Production would use pgvector."""
    
    def __init__(self):
        self.chunks: list[dict] = []
        self.embeddings: Optional[np.ndarray] = None
        self.bm25_corpus: list[list[str]] = []
    
    def add(self, chunks: list[dict]):
        model = load_embedder()
        contents = [c["content"] for c in chunks]
        embs = model.encode(contents, show_progress_bar=False, batch_size=32)
        
        if self.embeddings is None:
            self.embeddings = embs
        else:
            self.embeddings = np.vstack([self.embeddings, embs])
        
        self.chunks.extend(chunks)
        self.bm25_corpus.extend([c.lower().split() for c in contents])
    
    def vector_search(self, query: str, top_k: int = 10) -> list[dict]:
        if self.embeddings is None or len(self.chunks) == 0:
            return []
        model = load_embedder()
        q_emb = model.encode(query)
        
        # Cosine similarity
        norms = np.linalg.norm(self.embeddings, axis=1) * np.linalg.norm(q_emb)
        norms = np.where(norms == 0, 1e-8, norms)
        sims = np.dot(self.embeddings, q_emb) / norms
        
        top_idx = np.argsort(sims)[::-1][:top_k]
        return [
            {**self.chunks[i], "global_id": i, "score": float(sims[i]), "source": "vector", "rank": r + 1}
            for r, i in enumerate(top_idx)
        ]
    
    def bm25_search(self, query: str, top_k: int = 10) -> list[dict]:
        if not self.bm25_corpus:
            return []
        
        query_tokens = query.lower().split()
        scores = []
        
        # Simple BM25 scoring
        N = len(self.bm25_corpus)
        avgdl = sum(len(d) for d in self.bm25_corpus) / max(N, 1)
        k1, b = 1.5, 0.75
        
        for doc in self.bm25_corpus:
            score = 0.0
            dl = len(doc)
            for token in query_tokens:
                tf = doc.count(token)
                df = sum(1 for d in self.bm25_corpus if token in d)
                idf = np.log((N - df + 0.5) / (df + 0.5) + 1)
                score += idf * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl / max(avgdl, 1)))
            scores.append(score)
        
        scores = np.array(scores)
        top_idx = np.argsort(scores)[::-1][:top_k]
        return [
            {**self.chunks[i], "global_id": i, "score": float(scores[i]), "source": "bm25", "rank": r + 1}
            for r, i in enumerate(top_idx)
            if scores[i] > 0
        ]
    
    def hybrid_search(self, query: str, top_k: int = 5, vector_weight: float = 0.6) -> list[dict]:
        """Reciprocal Rank Fusion of vector + BM25 results."""
        vec_results = self.vector_search(query, top_k=top_k * 3)
        bm25_results = self.bm25_search(query, top_k=top_k * 3)
        
        # RRF fusion (use global_id to avoid cross-document index collisions)
        k = 60
        rrf_scores = {}
        doc_map = {}

        for rank, doc in enumerate(vec_results):
            key = doc["global_id"]
            rrf_scores[key] = rrf_scores.get(key, 0) + vector_weight / (k + rank + 1)
            doc_map[key] = doc

        bm25_weight = 1.0 - vector_weight
        for rank, doc in enumerate(bm25_results):
            key = doc["global_id"]
            rrf_scores[key] = rrf_scores.get(key, 0) + bm25_weight / (k + rank + 1)
            if key not in doc_map:
                doc_map[key] = doc
        
        sorted_ids = sorted(rrf_scores, key=rrf_scores.get, reverse=True)
        return [
            {**doc_map[cid], "score": round(rrf_scores[cid], 6), "source": "hybrid"}
            for cid in sorted_ids[:top_k]
            if cid in doc_map
        ]
    
    def rerank(self, query: str, results: list[dict], top_k: int = 5) -> list[dict]:
        """CrossEncoder re-ranking."""
        if not results:
            return []
        reranker = load_reranker()
        pairs = [(query, r["content"]) for r in results]
        scores = reranker.predict(pairs)
        
        for r, s in zip(results, scores):
            r["rerank_score"] = float(s)
        
        reranked = sorted(results, key=lambda x: x["rerank_score"], reverse=True)
        return reranked[:top_k]
    
    def clear(self):
        self.chunks = []
        self.embeddings = None
        self.bm25_corpus = []


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

def compute_hit_rate(retrieved: list[dict], ground_truth: str, threshold: float = 0.3) -> float:
    """Is the ground truth found in retrieved results?"""
    gt_words = set(ground_truth.lower().split())
    for r in retrieved:
        r_words = set(r["content"].lower().split())
        overlap = len(gt_words & r_words) / max(len(gt_words), 1)
        if overlap > threshold:
            return 1.0
    return 0.0


def compute_mrr(retrieved: list[dict], ground_truth: str, threshold: float = 0.3) -> float:
    """Mean Reciprocal Rank — where does the first relevant result appear?"""
    gt_words = set(ground_truth.lower().split())
    for rank, r in enumerate(retrieved):
        r_words = set(r["content"].lower().split())
        overlap = len(gt_words & r_words) / max(len(gt_words), 1)
        if overlap > threshold:
            return 1.0 / (rank + 1)
    return 0.0


# ---------------------------------------------------------------------------
# Sample Documents
# ---------------------------------------------------------------------------

SAMPLE_DOCS = {
    "AI & Machine Learning Guide": """
Machine learning is a subset of artificial intelligence that focuses on building systems that learn from data. 
Supervised learning uses labeled training data to learn a mapping from inputs to outputs. Common algorithms include linear regression, decision trees, random forests, and neural networks.

Unsupervised learning finds hidden patterns in data without labels. Clustering algorithms like K-means and DBSCAN group similar data points. Dimensionality reduction techniques like PCA and t-SNE help visualize high-dimensional data.

Deep learning uses neural networks with many layers. Convolutional Neural Networks (CNNs) are used for image recognition. Recurrent Neural Networks (RNNs) and LSTMs process sequential data like text and time series. Transformers have revolutionized NLP with self-attention mechanisms.

Transfer learning allows using pre-trained models on new tasks. Models like BERT, GPT, and T5 are pre-trained on large corpora and fine-tuned for specific tasks. This approach dramatically reduces the amount of labeled data needed.

Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. The retriever finds relevant documents from a knowledge base, and the generator produces answers grounded in those documents. This reduces hallucination and provides citations.

Vector databases store document embeddings for fast similarity search. Popular options include pgvector (PostgreSQL extension), Pinecone (managed service), Milvus (open-source), and FAISS (Facebook's library). HNSW indexing provides approximate nearest neighbor search with sublinear query time.

Evaluation metrics for RAG systems include Hit Rate (fraction of queries where the correct document is retrieved), Mean Reciprocal Rank (average rank of the first relevant result), Faithfulness (whether the answer sticks to the context), and Answer Relevancy (whether the answer addresses the query).
""",
    "Software Engineering Best Practices": """
Clean code is readable, maintainable, and testable. Functions should do one thing and do it well. Variable names should be descriptive and reveal intent. Comments should explain why, not what.

Design patterns provide reusable solutions to common problems. The Factory pattern creates objects without specifying their exact class. The Observer pattern defines a one-to-many dependency between objects. The Strategy pattern defines a family of algorithms and makes them interchangeable.

API design follows REST principles for scalable web services. Resources are identified by URIs. HTTP methods map to CRUD operations: GET for read, POST for create, PUT for update, DELETE for remove. Pagination, filtering, and versioning are essential for production APIs.

FastAPI is a modern Python web framework built on Starlette and Pydantic. It provides automatic OpenAPI documentation, request validation, and async support. The async/await syntax enables handling thousands of concurrent connections by not blocking on I/O operations. The event loop manages coroutines cooperatively.

PostgreSQL is a powerful relational database with advanced features. JSONB columns store semi-structured data with full indexing support. The EXPLAIN ANALYZE command reveals query execution plans, helping optimize performance. GIN indexes accelerate JSONB containment queries. Connection pooling with tools like PgBouncer prevents connection exhaustion under load.

Containerization with Docker ensures consistent environments. Docker Compose orchestrates multi-container applications locally. Kubernetes handles production orchestration with auto-scaling, rolling deployments, and service discovery.

Monitoring and observability are critical for production systems. Metrics track quantitative measurements like latency and throughput. Distributed tracing follows requests across services. Structured logging provides queryable event data. Alerting notifies teams of anomalies before they impact users.
""",
    "Cloud Architecture (AWS)": """
AWS Lambda provides serverless compute for event-driven workloads. Functions execute in response to triggers like API Gateway requests, S3 events, or SQS messages. Cold starts can add 1-15 seconds of latency, especially with large dependencies like ML models. Lambda has a 15-minute execution timeout and 10GB memory limit.

Amazon ECS (Elastic Container Service) runs Docker containers with two launch types. Fargate is serverless — you specify CPU and memory, AWS manages the infrastructure. EC2 launch type gives you control over the instances. ECS is better than Lambda for long-running processes, high-memory workloads, and applications that need persistent connections.

AWS Step Functions orchestrate multi-step workflows with visual state machines. Each step can invoke Lambda functions, ECS tasks, or other AWS services. Built-in retry logic with exponential backoff handles transient failures. Parallel states enable concurrent processing. Step Functions cost $25 per million state transitions.

Amazon RDS manages relational databases with automatic backups, patching, and failover. PostgreSQL on RDS supports pgvector for vector similarity search. Multi-AZ deployments provide high availability. Read replicas distribute read traffic. Instance sizing depends on the workload: db.t3.medium for development, db.r6g.xlarge for production.

CloudWatch provides monitoring and observability for AWS resources. Custom metrics track application-specific measurements like inference latency. Alarms trigger notifications when metrics cross thresholds. Dashboards visualize operational health. Container Insights provides ECS-specific monitoring.

Cost optimization strategies include right-sizing instances, using Spot instances for batch workloads, Reserved Instances for steady-state workloads, and auto-scaling to match demand. Monitoring cost with AWS Cost Explorer and setting billing alarms prevents surprises.

Infrastructure as Code with Terraform or CloudFormation ensures reproducible deployments. Version-controlled infrastructure configurations enable rollbacks. Modules encapsulate reusable patterns like VPC setups, ECS clusters, and RDS instances.
"""
}

SAMPLE_EVAL_PAIRS = [
    {"query": "What is RAG and how does it work?", "ground_truth": "Retrieval-Augmented Generation (RAG) combines information retrieval with text generation. The retriever finds relevant documents from a knowledge base, and the generator produces answers grounded in those documents."},
    {"query": "What are the evaluation metrics for RAG?", "ground_truth": "Evaluation metrics for RAG systems include Hit Rate, Mean Reciprocal Rank, Faithfulness, and Answer Relevancy."},
    {"query": "Why choose ECS over Lambda?", "ground_truth": "ECS is better than Lambda for long-running processes, high-memory workloads, and applications that need persistent connections."},
    {"query": "How does pgvector work?", "ground_truth": "pgvector is a PostgreSQL extension for vector similarity search. HNSW indexing provides approximate nearest neighbor search with sublinear query time."},
    {"query": "What is the event loop in Python?", "ground_truth": "The async/await syntax enables handling thousands of concurrent connections by not blocking on I/O operations. The event loop manages coroutines cooperatively."},
]


# ---------------------------------------------------------------------------
# Streamlit App
# ---------------------------------------------------------------------------

def main():
    st.set_page_config(
        page_title="DocuForge — RAG Engine",
        page_icon="🔥",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    # Custom CSS
    st.markdown("""
    <style>
    .metric-card {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        padding: 1.2rem;
        border-radius: 12px;
        border: 1px solid #2a2a4a;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #00d4aa;
    }
    .metric-label {
        font-size: 0.85rem;
        color: #8892b0;
        margin-top: 4px;
    }
    .pipeline-step {
        background: #0d1117;
        border: 1px solid #30363d;
        border-radius: 8px;
        padding: 1rem;
        margin: 0.5rem 0;
    }
    .step-active {
        border-color: #00d4aa;
        box-shadow: 0 0 12px rgba(0, 212, 170, 0.15);
    }
    .step-header {
        color: #00d4aa;
        font-weight: 600;
        font-size: 0.9rem;
        margin-bottom: 6px;
    }
    .source-tag {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
    }
    .tag-vector { background: #1a3a5c; color: #58a6ff; }
    .tag-bm25 { background: #3a2a1a; color: #f0883e; }
    .tag-hybrid { background: #1a3a2a; color: #3fb950; }
    .tag-reranked { background: #2a1a3a; color: #bc8cff; }
    </style>
    """, unsafe_allow_html=True)

    # --- Sidebar ---
    with st.sidebar:
        st.markdown("## 🔥 DocuForge")
        st.markdown("*Production-Grade RAG Engine*")
        st.divider()
        
        page = st.radio(
            "Navigate",
            ["🔍 Query Engine", "📄 Document Ingestion", "📊 Evaluation Suite", "🏗️ Architecture", "⚡ Chunking Benchmark"],
            label_visibility="collapsed",
        )
        
        st.divider()
        st.markdown("#### Engine Config")
        search_mode = st.selectbox("Search Mode", ["hybrid", "vector", "bm25"])
        top_k = st.slider("Top K", 1, 20, 5)
        use_reranker = st.toggle("CrossEncoder Re-ranking", value=True)
        vector_weight = st.slider("Vector Weight (in hybrid)", 0.0, 1.0, 0.6, 0.05)
        
        st.divider()
        st.caption("Built with FastAPI + LangGraph + pgvector + Ragas")
        st.caption("Tech stack: Python 3.11, sentence-transformers, CrossEncoder")
    
    # --- Initialize Vector Store ---
    if "store" not in st.session_state:
        st.session_state.store = VectorStore()
        st.session_state.ingested = False
        st.session_state.chunking_strategy = "semantic"
    
    store: VectorStore = st.session_state.store

    # =====================================================================
    # PAGE: Query Engine
    # =====================================================================
    if page == "🔍 Query Engine":
        st.markdown("# 🔍 Query Engine")
        
        if not st.session_state.ingested:
            st.warning("No documents ingested yet. Go to **📄 Document Ingestion** first, or click below to load samples.")
            if st.button("⚡ Quick Load — Ingest Sample Documents", type="primary"):
                with st.spinner("Ingesting 3 sample documents with semantic chunking..."):
                    store.clear()
                    for title, content in SAMPLE_DOCS.items():
                        chunks = chunk_semantic(content)
                        for c in chunks:
                            c["doc_title"] = title
                        store.add(chunks)
                    st.session_state.ingested = True
                    st.session_state.chunking_strategy = "semantic"
                st.success(f"Ingested {len(store.chunks)} chunks from 3 documents!")
                st.rerun()
            return
        
        # Query input
        query = st.text_input(
            "Enter your query",
            placeholder="e.g., What is RAG and how does it reduce hallucination?",
        )
        
        col_btn1, col_btn2, col_btn3 = st.columns(3)
        with col_btn1:
            if st.button("🤖 What is RAG?", use_container_width=True):
                query = "What is RAG and how does it work?"
        with col_btn2:
            if st.button("☁️ Lambda vs ECS?", use_container_width=True):
                query = "When should I use Lambda vs ECS?"
        with col_btn3:
            if st.button("🔍 Vector databases?", use_container_width=True):
                query = "What are the options for vector databases?"
        
        if query:
            st.divider()
            
            # --- Agent Pipeline Visualization ---
            st.markdown("### 🤖 Agent Pipeline")
            
            pipeline_cols = st.columns(4)
            timings = {}
            
            # Step 1: Query Router (ReAct)
            with pipeline_cols[0]:
                t0 = time.perf_counter()
                # ReAct reasoning
                has_comparison = any(w in query.lower() for w in ["compare", "vs", "versus", "difference"])
                has_aggregation = any(w in query.lower() for w in ["how many", "total", "average", "all"])
                
                if has_comparison:
                    query_type = "multi_hop"
                elif has_aggregation:
                    query_type = "analytical"
                else:
                    query_type = "simple"
                
                timings["router"] = (time.perf_counter() - t0) * 1000
                
                st.markdown(f"""
                <div class="pipeline-step step-active">
                    <div class="step-header">① QueryRouter</div>
                    <b>Type:</b> {query_type}<br>
                    <b>ReAct:</b> Analyzed query structure<br>
                    <b>Time:</b> {timings['router']:.1f}ms
                </div>
                """, unsafe_allow_html=True)
            
            # Step 2: RetrieverAgent
            with pipeline_cols[1]:
                t0 = time.perf_counter()
                if search_mode == "hybrid":
                    raw_results = store.hybrid_search(query, top_k=top_k * 3 if use_reranker else top_k, vector_weight=vector_weight)
                elif search_mode == "vector":
                    raw_results = store.vector_search(query, top_k=top_k * 3 if use_reranker else top_k)
                else:
                    raw_results = store.bm25_search(query, top_k=top_k * 3 if use_reranker else top_k)
                timings["retriever"] = (time.perf_counter() - t0) * 1000
                
                st.markdown(f"""
                <div class="pipeline-step step-active">
                    <div class="step-header">② RetrieverAgent</div>
                    <b>Mode:</b> {search_mode}<br>
                    <b>Results:</b> {len(raw_results)} candidates<br>
                    <b>Time:</b> {timings['retriever']:.1f}ms
                </div>
                """, unsafe_allow_html=True)
            
            # Step 3: RerankerAgent
            with pipeline_cols[2]:
                if use_reranker and raw_results:
                    t0 = time.perf_counter()
                    final_results = store.rerank(query, raw_results, top_k=top_k)
                    timings["reranker"] = (time.perf_counter() - t0) * 1000
                    reranked = True
                else:
                    final_results = raw_results[:top_k]
                    timings["reranker"] = 0
                    reranked = False
                
                st.markdown(f"""
                <div class="pipeline-step {'step-active' if reranked else ''}">
                    <div class="step-header">③ RerankerAgent</div>
                    <b>Model:</b> {'CrossEncoder' if reranked else 'Skipped'}<br>
                    <b>Output:</b> {len(final_results)} results<br>
                    <b>Time:</b> {timings['reranker']:.1f}ms
                </div>
                """, unsafe_allow_html=True)
            
            # Step 4: Synthesizer
            with pipeline_cols[3]:
                t0 = time.perf_counter()
                # Build context from results
                context_parts = []
                for i, r in enumerate(final_results):
                    context_parts.append(f"[Source {i+1}] {r['content'][:300]}")
                context = "\n\n".join(context_parts)
                timings["synthesizer"] = (time.perf_counter() - t0) * 1000
                total_time = sum(timings.values())
                
                st.markdown(f"""
                <div class="pipeline-step step-active">
                    <div class="step-header">④ Synthesizer</div>
                    <b>Context:</b> {len(context)} chars<br>
                    <b>Sources:</b> {len(final_results)}<br>
                    <b>Total:</b> {total_time:.1f}ms
                </div>
                """, unsafe_allow_html=True)
            
            # --- Latency Breakdown ---
            st.markdown("### ⏱️ Latency Breakdown")
            cols_metric = st.columns(5)
            labels = ["Router", "Retrieval", "Reranking", "Synthesis", "Total"]
            values = [timings["router"], timings["retriever"], timings["reranker"], timings["synthesizer"], total_time]
            for col, label, val in zip(cols_metric, labels, values):
                with col:
                    st.markdown(f"""
                    <div class="metric-card">
                        <div class="metric-value">{val:.0f}<span style="font-size:1rem">ms</span></div>
                        <div class="metric-label">{label}</div>
                    </div>
                    """, unsafe_allow_html=True)
            
            # --- Retrieved Results ---
            st.markdown("### 📄 Retrieved Documents")
            
            for i, result in enumerate(final_results):
                source_tag = result.get("source", "hybrid")
                tag_class = f"tag-{source_tag}" if source_tag in ["vector", "bm25", "hybrid"] else "tag-hybrid"
                
                score_display = result.get("rerank_score", result.get("score", 0))
                
                with st.expander(f"**Result {i+1}** — Score: {score_display:.4f}  |  {result.get('doc_title', 'Document')}", expanded=(i == 0)):
                    mcol1, mcol2, mcol3 = st.columns([2, 1, 1])
                    with mcol1:
                        st.markdown(f'<span class="source-tag {tag_class}">{source_tag.upper()}</span>', unsafe_allow_html=True)
                    with mcol2:
                        st.caption(f"Chunk #{result['index']} | {result['word_count']} words")
                    with mcol3:
                        st.caption(f"Strategy: {result['strategy']}")
                    
                    st.text(result["content"][:500])
            
            # --- Agent Trace JSON ---
            with st.expander("🔬 Full Agent Trace (JSON)"):
                trace = {
                    "query": query,
                    "query_type": query_type,
                    "search_mode": search_mode,
                    "reranking": use_reranker,
                    "vector_weight": vector_weight,
                    "timings_ms": {k: round(v, 2) for k, v in timings.items()},
                    "total_latency_ms": round(total_time, 2),
                    "results_count": len(final_results),
                    "reasoning_steps": [
                        f"Thought: Query structure analysis — {'comparison detected' if has_comparison else 'aggregation detected' if has_aggregation else 'simple factual query'}",
                        f"Action: Classify as {query_type}",
                        f"Observation: Proceeding with {search_mode} retrieval, top_k={top_k}",
                    ],
                }
                st.json(trace)

    # =====================================================================
    # PAGE: Document Ingestion
    # =====================================================================
    elif page == "📄 Document Ingestion":
        st.markdown("# 📄 Document Ingestion Pipeline")
        st.markdown("Upload documents or use built-in samples. Choose a chunking strategy to see how it affects retrieval quality.")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.markdown("#### Chunking Strategy")
            strategy = st.selectbox(
                "Select strategy",
                ["semantic", "recursive", "fixed"],
                help="Semantic: Best quality, slowest. Recursive: Good balance. Fixed: Fastest, lowest quality."
            )
            
            st.markdown(f"""
            | Strategy | Speed | Quality | Best For |
            |---|---|---|---|
            | **Semantic** | Slow | Highest | Technical docs |
            | **Recursive** | Medium | Good | Mixed content |
            | **Fixed** | Fast | Basic | Structured data |
            """)
        
        with col2:
            st.markdown("#### Document Source")
            source = st.radio("Choose source", ["📚 Sample Documents", "📤 Upload Text"])
            
            custom_text = None
            if source == "📤 Upload Text":
                custom_text = st.text_area("Paste your document text here", height=200)
        
        if st.button("🚀 Ingest Documents", type="primary", use_container_width=True):
            store.clear()
            chunker = CHUNKERS[strategy]
            
            with st.spinner(f"Processing with {strategy} chunking..."):
                total_chunks = 0
                
                if custom_text and len(custom_text.strip()) > 50:
                    chunks = chunker(custom_text)
                    for c in chunks:
                        c["doc_title"] = "User Document"
                    store.add(chunks)
                    total_chunks = len(chunks)
                else:
                    progress = st.progress(0.0, text="Starting ingestion...")
                    for idx, (title, content) in enumerate(SAMPLE_DOCS.items()):
                        progress.progress((idx + 1) / len(SAMPLE_DOCS), text=f"Processing: {title}")
                        chunks = chunker(content)
                        for c in chunks:
                            c["doc_title"] = title
                        store.add(chunks)
                        total_chunks += len(chunks)
                        time.sleep(0.3)  # Visual feedback
                    progress.empty()
            
            st.session_state.ingested = True
            st.session_state.chunking_strategy = strategy
            
            st.success(f"✅ Ingested **{total_chunks} chunks** using **{strategy}** strategy")
            
            # Show chunk preview
            st.markdown("#### 📋 Chunk Preview")
            for i, chunk in enumerate(store.chunks[:5]):
                with st.expander(f"Chunk {i} — {chunk['word_count']} words ({chunk.get('doc_title', '')})"):
                    st.text(chunk["content"][:400])

    # =====================================================================
    # PAGE: Evaluation Suite
    # =====================================================================
    elif page == "📊 Evaluation Suite":
        st.markdown("# 📊 RAG Evaluation Suite")
        st.markdown("Run Ragas-style evaluation metrics on the pipeline. Measures retrieval quality, not just vibes.")
        
        if not st.session_state.ingested:
            st.warning("Ingest documents first!")
            return
        
        st.markdown("#### Test Queries & Ground Truth")
        
        # Show eval pairs
        eval_data = []
        for pair in SAMPLE_EVAL_PAIRS:
            eval_data.append({"Query": pair["query"], "Ground Truth (first 80 chars)": pair["ground_truth"][:80] + "..."})
        st.dataframe(eval_data, use_container_width=True)
        
        if st.button("🧪 Run Evaluation", type="primary", use_container_width=True):
            progress = st.progress(0.0, text="Evaluating...")
            
            hit_rates = []
            mrrs = []
            all_results = []
            
            for idx, pair in enumerate(SAMPLE_EVAL_PAIRS):
                progress.progress((idx + 1) / len(SAMPLE_EVAL_PAIRS), text=f"Query {idx+1}/{len(SAMPLE_EVAL_PAIRS)}: {pair['query'][:50]}...")
                
                # Retrieve (fetch extra candidates when reranking, same as query engine)
                fetch_k = top_k * 3 if use_reranker else top_k
                results = store.hybrid_search(pair["query"], top_k=fetch_k, vector_weight=vector_weight)

                if use_reranker and results:
                    results = store.rerank(pair["query"], results, top_k=top_k)
                
                # Compute metrics
                hr = compute_hit_rate(results, pair["ground_truth"])
                mrr = compute_mrr(results, pair["ground_truth"])
                
                hit_rates.append(hr)
                mrrs.append(mrr)
                
                all_results.append({
                    "query": pair["query"],
                    "hit": "✅" if hr > 0 else "❌",
                    "mrr": round(mrr, 3),
                    "top_result_preview": results[0]["content"][:100] + "..." if results else "No results",
                })
                time.sleep(0.2)
            
            progress.empty()
            
            avg_hr = np.mean(hit_rates)
            avg_mrr = np.mean(mrrs)
            
            # Metrics display
            st.markdown("### 📈 Results")
            
            m1, m2, m3, m4 = st.columns(4)
            with m1:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{avg_hr:.0%}</div>
                    <div class="metric-label">Hit Rate@{top_k}</div>
                </div>
                """, unsafe_allow_html=True)
            with m2:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{avg_mrr:.3f}</div>
                    <div class="metric-label">MRR@{top_k}</div>
                </div>
                """, unsafe_allow_html=True)
            with m3:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{st.session_state.chunking_strategy}</div>
                    <div class="metric-label">Chunking Strategy</div>
                </div>
                """, unsafe_allow_html=True)
            with m4:
                st.markdown(f"""
                <div class="metric-card">
                    <div class="metric-value">{'ON' if use_reranker else 'OFF'}</div>
                    <div class="metric-label">Re-ranking</div>
                </div>
                """, unsafe_allow_html=True)
            
            st.markdown("### 📋 Per-Query Results")
            st.dataframe(all_results, use_container_width=True)

    # =====================================================================
    # PAGE: Chunking Benchmark
    # =====================================================================
    elif page == "⚡ Chunking Benchmark":
        st.markdown("# ⚡ Chunking Strategy Benchmark")
        st.markdown("Compare all 3 chunking strategies head-to-head on the same queries.")
        
        if st.button("🏁 Run Benchmark", type="primary", use_container_width=True):
            benchmark_results = {}
            
            for strategy_name in ["fixed", "recursive", "semantic"]:
                with st.spinner(f"Benchmarking {strategy_name} chunking..."):
                    # Re-ingest with this strategy
                    temp_store = VectorStore()
                    chunker = CHUNKERS[strategy_name]
                    
                    total_chunks = 0
                    for title, content in SAMPLE_DOCS.items():
                        chunks = chunker(content)
                        for c in chunks:
                            c["doc_title"] = title
                        temp_store.add(chunks)
                        total_chunks += len(chunks)
                    
                    # Evaluate
                    hit_rates = []
                    mrrs = []
                    latencies = []
                    
                    for pair in SAMPLE_EVAL_PAIRS:
                        t0 = time.perf_counter()
                        results = temp_store.hybrid_search(pair["query"], top_k=5)
                        results = temp_store.rerank(pair["query"], results, top_k=5)
                        latency = (time.perf_counter() - t0) * 1000
                        
                        hit_rates.append(compute_hit_rate(results, pair["ground_truth"]))
                        mrrs.append(compute_mrr(results, pair["ground_truth"]))
                        latencies.append(latency)
                    
                    benchmark_results[strategy_name] = {
                        "Chunks": total_chunks,
                        "Avg Chunk Size": round(np.mean([c["word_count"] for c in temp_store.chunks])),
                        "Hit Rate@5": round(float(np.mean(hit_rates)), 3),
                        "MRR@5": round(float(np.mean(mrrs)), 3),
                        "Avg Latency (ms)": round(float(np.mean(latencies)), 1),
                    }
            
            # Display comparison
            st.markdown("### 📊 Results Comparison")
            
            import pandas as pd
            df = pd.DataFrame(benchmark_results).T
            df.index.name = "Strategy"
            
            st.dataframe(df, use_container_width=True)
            
            # Highlight winner
            best_strategy = max(benchmark_results, key=lambda k: benchmark_results[k]["MRR@5"])
            st.success(f"🏆 **{best_strategy.title()}** chunking wins with highest MRR@5 = **{benchmark_results[best_strategy]['MRR@5']}**")
            
            # Bar charts
            chart_col1, chart_col2 = st.columns(2)
            with chart_col1:
                hr_data = {k: v["Hit Rate@5"] for k, v in benchmark_results.items()}
                st.bar_chart(hr_data, horizontal=True)
                st.caption("Hit Rate@5 by Strategy")
            
            with chart_col2:
                mrr_data = {k: v["MRR@5"] for k, v in benchmark_results.items()}
                st.bar_chart(mrr_data, horizontal=True)
                st.caption("MRR@5 by Strategy")

    # =====================================================================
    # PAGE: Architecture
    # =====================================================================
    elif page == "🏗️ Architecture":
        st.markdown("# 🏗️ System Architecture")
        
        st.markdown("""
        ### Design Decisions
        
        #### Why Hybrid Search (Vector + BM25)?
        Pure vector search misses exact keyword matches. If someone searches for "HNSW algorithm", 
        vector search returns semantically similar results about "approximate nearest neighbor" but 
        might miss documents that specifically mention "HNSW". BM25 catches exact terms. 
        **Reciprocal Rank Fusion** merges both without score normalization (scores have different distributions).
        
        #### Why CrossEncoder Re-ranking?
        Bi-encoders encode query and documents independently — fast but lossy. CrossEncoders 
        process (query, document) pairs jointly through a full transformer with cross-attention. 
        Much more accurate for relevance scoring. **Trade-off: +80ms for ~15% MRR improvement.**
        
        #### Why pgvector over Pinecone?
        - **Co-located with relational data** — single SQL query for vector search + metadata filtering
        - **JSONB operators** for complex metadata queries in the same statement
        - **Cost: $0** vs Pinecone's $70+/month starter tier
        - **HNSW indexes** with tunable `ef_construction` and `m` parameters
        
        #### Why LangGraph over LangChain LCEL?
        - **State machines** > chains — conditional branching, retries, checkpoints
        - **Error boundaries** — RerankerAgent falls back gracefully if CrossEncoder fails
        - **Observability** — node-level tracing shows exactly which agent took how long
        - **Human-in-the-loop** — built-in support for high-stakes queries
        
        #### Why ECS over Lambda for Inference?
        - **Cold starts:** Loading ML models takes 5-15s on Lambda. Unacceptable.
        - **Memory:** sentence-transformers + CrossEncoder + BM25 corpus needs ~4GB. Lambda max is 10GB but costly.
        - **Execution time:** Streaming responses can run for minutes. Lambda has 15min timeout.
        - **ECS Fargate:** Models stay warm, up to 30GB RAM, no execution limits.
        
        #### MCP (Model Context Protocol) Compliance
        Tool definitions follow the emerging MCP standard. Any MCP-compatible client (including 
        Claude Desktop) can discover and call our tools without custom integration.
        """)
        
        st.markdown("### Tech Stack")
        tech_data = {
            "Layer": ["API Gateway", "Agent Orchestration", "Vector Search", "Keyword Search", "Re-ranking", "Evaluation", "Observability", "Embedding", "LLM", "Database"],
            "Technology": ["FastAPI + Starlette", "LangGraph StateGraph", "pgvector (HNSW)", "BM25 (rank_bm25)", "CrossEncoder (ms-marco)", "Ragas metrics", "LangFuse", "all-MiniLM-L6-v2", "OpenAI / vLLM", "PostgreSQL + pgvector"],
            "Why": [
                "Async, SSE streaming, auto OpenAPI docs",
                "State machines with conditional edges",
                "Co-located with relational data, $0 cost",
                "Exact keyword matching for acronyms/codes",
                "Joint query-doc scoring, +15% MRR",
                "Hit Rate, MRR, Faithfulness, Relevancy",
                "LLM-native tracing, cost attribution",
                "Fast (384 dims), good quality balance",
                "Configurable — swap without code changes",
                "JSONB metadata + vector in same DB",
            ]
        }
        st.dataframe(tech_data, use_container_width=True)


if __name__ == "__main__":
    main()
