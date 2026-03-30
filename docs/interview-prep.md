# DocuForge — Interview Talking Points & Technical Deep-Dive

> Use this as your cheat sheet before and during the interview.
> Each section maps to a JD requirement with ready-to-use answers.

---

## 1. OPENING — "Tell me about yourself / a recent project"

**Script:**
"I'm a Senior ML Engineer with 5+ years of experience, with the last 2 years
focused specifically on LLM systems and agent-based architectures. Most recently,
I built DocuForge — a production-grade RAG engine that goes beyond basic chatbot
patterns. It uses a LangGraph state machine for multi-agent orchestration, hybrid
retrieval combining pgvector and BM25 with CrossEncoder re-ranking, and has a
built-in evaluation pipeline using Ragas metrics. I designed it with the same
architectural rigor I'd apply to any production backend — proper async patterns,
connection pooling, observability, and infrastructure-as-code."

**Why this works:** Immediately positions you as an engineer who builds systems,
not someone who just calls APIs.

---

## 2. PYTHON ENGINEERING — Expected Questions & Answers

### Q: "Explain generators vs list comprehensions. When would you use each?"

**A:** "Generators are lazy iterators — they yield values one at a time without
storing the entire sequence in memory. In DocuForge, I use generators for SSE
streaming responses. When we stream an LLM response to the client, each token
gets yielded as it arrives. If I used a list, I'd need to buffer the entire
response before sending anything, which defeats the purpose of streaming.

The trade-off is that generators can only be iterated once. For the BM25 scoring
where I need to access the same corpus multiple times, I use a list because the
data needs to persist. The rule of thumb: generator when you're processing a
sequence once and want memory efficiency, list when you need random access or
multiple passes."

### Q: "Explain async/await and the event loop. Why FastAPI?"

**A:** "Python's event loop uses cooperative multitasking — when an async function
hits an I/O operation like a database query or HTTP call, it yields control back
to the event loop, which can then serve other requests. This is fundamentally
different from threading where the OS does preemptive switching.

I chose FastAPI over Flask because our RAG pipeline has multiple I/O-bound steps:
database queries for vector search, BM25 corpus loading, and LLM API calls.
With FastAPI + asyncio, a single worker can handle hundreds of concurrent requests
by interleaving these I/O waits. Flask would need one thread per request, eating
memory at scale.

But here's the nuance — CPU-bound work like embedding computation blocks the
event loop. That's why in my ingestion pipeline, I use ProcessPoolExecutor via
asyncio.run_in_executor() for PDF parsing and embedding generation. The event
loop delegates CPU work to separate processes and gets notified when it's done."

### Q: "Context managers — where do you use them and why?"

**A:** "Context managers guarantee cleanup, which is critical for resource
management. In DocuForge, I use them for:

1. **Database sessions** — `async with get_db_session() as session:` guarantees
   the connection is returned to the pool even if the query throws an exception.
   Without this, connection leaks would exhaust the pool under load.

2. **LangFuse tracing** — `with tracer.trace_span('retrieval') as span:` ensures
   the span is properly closed and metrics are recorded even on errors.

3. **Application lifespan** — FastAPI's `@asynccontextmanager` lifespan manages
   DB pool initialization on startup and cleanup on shutdown.

The key insight: context managers turn resource management from a discipline
problem into a structural one. You can't forget to close a connection if the
`with` block does it for you."

### Q: "Multithreading vs Multiprocessing — when each?"

**A:** "Python's GIL means threads can't achieve true parallelism for CPU work.
So the decision is simple:

- **Multithreading:** I/O-bound tasks. Multiple database queries, concurrent API
  calls. Threads release the GIL during I/O, so they interleave well.

- **Multiprocessing:** CPU-bound tasks. Each process gets its own Python
  interpreter and GIL. In DocuForge, PDF parsing with PyMuPDF is CPU-intensive,
  so I use a ProcessPoolExecutor with 4 workers. Same for batch embedding
  computation.

In practice, for our async FastAPI app, most I/O concurrency comes from asyncio,
not threads. I use multiprocessing specifically for the heavy CPU work in the
ingestion pipeline."

---

## 3. RAG & NLP — Expected Questions & Answers

### Q: "Walk me through your RAG pipeline. Why hybrid search?"

**A:** "The pipeline has four stages: Retrieval → Fusion → Reranking → Generation.

For retrieval, I use hybrid search because pure vector search has a blind spot:
it misses exact keyword matches. If someone searches for 'HNSW algorithm', vector
search might return results about 'approximate nearest neighbor' which is
semantically related but doesn't mention HNSW specifically. BM25 catches exact
terms like acronyms and product codes.

I run both searches in parallel using asyncio.gather() — vector via pgvector's
HNSW index, BM25 via rank_bm25 in memory. Then I fuse results using Reciprocal
Rank Fusion rather than score normalization, because vector cosine similarity
scores and BM25 scores have completely different distributions. RRF uses rank
positions only, making it distribution-agnostic.

After fusion, I apply CrossEncoder re-ranking. The initial bi-encoder retrieval
encodes query and documents independently — fast but lossy. The CrossEncoder
processes each (query, document) pair through a full transformer with cross-
attention, giving much more accurate relevance scores. The trade-off is latency:
about 80ms extra for 50 candidates, but it improves MRR by roughly 15%."

### Q: "How do you choose a chunking strategy?"

**A:** "I implemented three strategies and benchmarked them:

**Fixed-size (512 tokens):** Simplest. Split at token boundaries. Hit Rate 0.72.
Problem: cuts mid-sentence, breaks context.

**Recursive Character:** Tries natural boundaries — paragraphs first, then
sentences, then words. Hit Rate 0.78. Better context preservation, but topic
shifts within a chunk still hurt retrieval.

**Semantic chunking:** Uses sentence-transformers to embed each sentence, then
detects topic boundaries where cosine similarity between consecutive sentences
drops below a threshold. Hit Rate 0.85. Chunks are coherent units of information.

The trade-off is speed: semantic chunking is 3-5x slower because it requires
embedding every sentence. But this is an offline ingestion cost, not a query-time
cost. For technical documents, the 13-point Hit Rate improvement is worth it."

### Q: "What evaluation metrics do you use?"

**A:** "Four metrics, each measuring a different quality dimension:

- **Hit Rate@K:** 'Is the right document in my top-K results?' Binary per query,
  averaged across queries. Measures recall.

- **MRR@K (Mean Reciprocal Rank):** 'How high is the right document ranked?'
  If it's first, MRR=1. If third, MRR=0.33. Measures ranking quality.

- **Faithfulness:** 'Does the answer stick to the retrieved context?' Uses
  LLM-as-judge to detect hallucination. Critical for enterprise trust.

- **Answer Relevancy:** 'Does the answer actually address the question?' Also
  LLM-as-judge. Catches cases where retrieval is good but generation drifts.

I expose these as an API endpoint (/api/v1/evaluate) so they can be integrated
into CI/CD. If a model update drops MRR below a threshold, the deployment fails."

---

## 4. AGENTIC WORKFLOWS — Expected Questions & Answers

### Q: "Why LangGraph over LangChain?"

**A:** "LangChain's LCEL (LangChain Expression Language) is essentially function
composition — it's a pipe. That works for linear flows, but production RAG needs:

1. **Conditional routing:** My QueryRouter classifies queries as simple, multi-hop,
   or analytical. Multi-hop queries trigger parallel retrievals. LCEL can't
   express this cleanly.

2. **State machines:** LangGraph's StateGraph lets each agent read and write to
   a typed state object. The RerankerAgent can see what the RetrieverAgent found.
   LCEL passes data through positional args — fragile and hard to debug.

3. **Error boundaries:** If my CrossEncoder fails, the RerankerAgent falls back
   to the original ranking order. LangGraph handles this with conditional edges.
   In LCEL, you'd need try-catch around every chain step.

4. **Observability:** LangGraph exposes node-level tracing. I can see exactly
   which agent took how long and what state it produced. LCEL gives you one blob."

### Q: "What is MCP and why does it matter?"

**A:** "MCP — Model Context Protocol — is an emerging standard for how AI agents
discover and call tools. Think of it as OpenAPI but for agent-tool interaction.

Before MCP, every framework had its own tool-calling format. LangChain uses one
schema, AutoGen uses another, Claude uses another. If you built a tool for one
framework, you'd rewrite it for another.

MCP standardizes: tool discovery (what tools exist), invocation (how to call them),
authentication, and data types. In DocuForge, my tools follow MCP schemas, so any
MCP-compatible client — including Claude Desktop — can call my search_docs or
summarize_context tools without custom integration.

It's early, but it's the direction the industry is moving. Having MCP-compliant
tools shows you're thinking about interoperability, not just making things work
in one framework."

### Q: "Explain the ReAct pattern."

**A:** "ReAct stands for Reason + Act. It's a prompting pattern where the agent
explicitly reasons before taking action:

1. **Thought:** 'This query contains a comparison, so it needs multiple retrievals'
2. **Action:** 'Classify as multi_hop, split query, search each part'
3. **Observation:** 'Got 12 results for part 1, 8 for part 2, 3 overlap'

The key insight is that making reasoning explicit improves decision quality AND
debuggability. When something goes wrong, I can see exactly why the agent chose
a particular path. In my QueryRouter, the ReAct reasoning steps are stored in
the agent trace and exposed via the API."

---

## 5. AWS / CLOUD — Expected Questions & Answers

### Q: "Lambda vs ECS vs Batch — when do you use each?"

**A:** "The decision comes down to three factors: cold starts, execution time,
and memory requirements.

**Lambda:** Great for lightweight, stateless operations. I use it for health
checks, webhook handlers, and the parsing step of my ingestion pipeline (PDF to
text is fast). But Lambda has a 15-minute timeout and 10GB memory limit. Loading
sentence-transformers alone takes 500MB, and a cold start with ML models adds
5-15 seconds. Unacceptable for user-facing inference.

**ECS Fargate:** My inference service runs here. Models stay loaded in memory
(no cold starts), I get up to 30GB RAM for the BM25 corpus + embedding model +
CrossEncoder, and there's no execution time limit for streaming responses. The
trade-off is cost — you're paying for always-on compute. But for a production
inference service, this is the right choice.

**Batch:** I'd use this for large-scale background jobs like re-embedding an
entire corpus after an embedding model update. It can spin up hundreds of
instances, process the work, and shut down. No need for ECS's always-on
availability for a job that runs once a month.

The key is not picking one — it's knowing which workload maps to which service."

### Q: "How do you monitor inference latency?"

**A:** "Three layers:

1. **Application level:** LangFuse traces every agent step — I see exactly how
   long vector search, BM25, reranking, and LLM generation each take. This is
   where I debug 'why was this query slow?'

2. **Infrastructure level:** CloudWatch custom metrics for p50, p95, p99 latency.
   Alarms trigger when p95 exceeds 3 seconds for 5 minutes. This catches systemic
   degradation.

3. **Request level:** Every API response includes X-Response-Time-Ms header and
   Server-Timing header. Clients can log these for their own monitoring.

The important metric is p95, not average. Average hides tail latency. If your
average is 200ms but p95 is 5 seconds, 5% of your users are having a terrible
experience."

---

## 6. DATABASE — Expected Questions & Answers

### Q: "Why pgvector over Pinecone or Milvus?"

**A:** "Three reasons:

1. **Data co-location:** My metadata is relational — document ownership, access
   controls, timestamps. With pgvector, vectors and metadata live in the same
   database. A single SQL query does vector search AND metadata filtering using
   JSONB's @> operator. With Pinecone, I'd need to query vectors first, then
   join with a separate PostgreSQL for metadata — two network hops.

2. **JSONB filtering:** PostgreSQL's JSONB with GIN indexes lets me do complex
   metadata queries: 'find documents from the engineering department created
   after January 2024 that are tagged as confidential.' Pinecone's metadata
   filtering is limited compared to full SQL.

3. **Cost:** pgvector is free. Pinecone starts at $70/month. For enterprise
   deployments where the client already has PostgreSQL, adding pgvector is a
   configuration change, not a new service.

The trade-off: Pinecone handles sharding and scaling automatically. With pgvector,
you manage your own PostgreSQL scaling. For our use case (millions, not billions
of vectors), pgvector on RDS handles it fine."

### Q: "EXPLAIN ANALYZE — how do you optimize queries?"

**A:** "First, I always check if the HNSW index is being used. If PostgreSQL
falls back to a sequential scan on 1M vectors, the query goes from 15ms to 30
seconds.

Key things I look for in EXPLAIN ANALYZE:
- 'Index Scan using idx_chunks_embedding_hnsw' — good, using the index
- 'Seq Scan on document_chunks' — bad, missing index or bad query plan
- 'Rows Removed by Filter' — if this is high, my metadata filter is too broad
- 'Buffers: shared hit' — high hit ratio means the working set fits in cache

Common optimizations:
- Set `hnsw.ef_search = 40` for dev, `100` for production (recall vs speed)
- Use `work_mem = 256MB` to avoid disk spills during vector sorts
- Composite queries (vector + metadata) sometimes need query plan hints"

---

## 7. SITUATIONAL QUESTIONS

### Q: "How would you handle a RAG pipeline that's producing hallucinations?"

**A:** "Systematic approach:

1. **Measure it:** Run the Ragas faithfulness metric on a test set. This gives
   a baseline number.

2. **Check retrieval:** If Hit Rate is low, the right documents aren't being
   retrieved. Fix chunking strategy or embedding model.

3. **Check re-ranking:** If Hit Rate is good but MRR is low, the right
   documents are retrieved but not ranked high enough. Tune the CrossEncoder
   or adjust RRF weights.

4. **Check generation:** If both retrieval metrics are good, the LLM is
   hallucinating despite having the right context. Tighten the system prompt:
   'Answer ONLY using the provided context. Say I don't know if unsure.'

5. **Add guardrails:** Post-generation fact-checking — extract claims from the
   answer and verify each against the source documents."

### Q: "How would you scale this to billions of documents?"

**A:** "Several changes:

- **Sharding:** Partition pgvector by document category or tenant. Each shard
  has its own HNSW index.
- **Pre-filtering:** Move metadata filtering before vector search using
  partition pruning, not post-search filtering.
- **Tiered storage:** Hot data (recent, frequent) in pgvector. Cold data in
  cheaper storage with on-demand loading.
- **Dedicated vector DB:** At billions scale, I'd consider Milvus or Qdrant
  for the vector layer while keeping PostgreSQL for metadata. The co-location
  advantage diminishes when you need distributed vector indexes.
- **Approximate methods:** Lower HNSW ef_search for speed, add a fast pre-filter
  using quantized vectors (Product Quantization) before full-precision search."

---

## 8. QUESTIONS TO ASK THEM

1. "What's the current state of your RAG pipeline — basic retrieval, or do you
   already have hybrid search and re-ranking?"

2. "What volume of documents are you working with, and what's the target latency
   for queries?"

3. "Are you using managed vector databases like Pinecone, or self-hosted solutions?"

4. "How much of the agent orchestration is already built, versus greenfield?"

5. "What does your evaluation process look like today — do you have automated
   quality metrics, or is it manual testing?"

6. "Is the team leaning toward any specific LLM provider, or is provider
   flexibility important?"

---

## 9. YOUR STACK ALIGNMENT

| JD Requirement | Your Experience | DocuForge Demo |
|---|---|---|
| LangGraph | Used in DocuForge | StateGraph orchestrator |
| CrewAI | Familiar, used for prototyping | Can discuss trade-offs |
| AutoGen | Familiar, multi-agent patterns | Can discuss comparison |
| vLLM | Production self-hosting exp | LLM client supports vLLM |
| Milvus/Qdrant | Used Milvus, know Qdrant | Chose pgvector (can explain why) |
| LangFuse | Integrated in DocuForge | Full tracing implementation |
| MCP | Implemented in DocuForge | Tool registry with MCP schema |
| FastAPI | Core of DocuForge | Async gateway + SSE streaming |
| pgvector | Core of DocuForge | HNSW indexes, EXPLAIN ANALYZE |
| Ragas | Core of DocuForge | Evaluation endpoint |

**Key message:** "I don't just know these tools — I've made architectural
decisions about when to use each one and can explain the trade-offs."
