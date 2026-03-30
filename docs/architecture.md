# AWS Deployment Architecture — DocuForge

## Overview

DocuForge is designed for AWS-native deployment with three compute tiers optimized for different workload characteristics.

## Compute Tier Selection

### Why ECS Fargate for Inference (not Lambda)

| Factor | Lambda | ECS Fargate | Decision |
|--------|--------|-------------|----------|
| Cold start | 5-15s (ML models) | 0ms (always warm) | **ECS wins** |
| Memory limit | 10GB max | 30GB+ | **ECS wins** |
| Execution time | 15min max | Unlimited | **ECS wins** |
| GPU support | None | Yes (GPU tasks) | **ECS wins** |
| Cost at low volume | Pay-per-invoke | Always-on cost | Lambda wins |
| Scaling speed | Instant (1000+ concurrent) | 2-5min new tasks | Lambda wins |

**Verdict**: LLM inference loads sentence-transformers (~500MB), CrossEncoder (~260MB), and maintains BM25 corpus in memory. Lambda's cold start would add 5-15s to every query after idle periods. ECS keeps models warm.

### Why Lambda for Lightweight Operations

- Health checks, webhook handlers, async notifications
- Sub-100ms execution, minimal memory
- Cost: ~$0.20/million invocations vs $30+/month for idle ECS task

### Why Step Functions for Ingestion Pipeline

```
┌─────────────┐     ┌─────────────┐     ┌──────────────┐     ┌───────────┐
│  S3 Upload  │────▶│  Parse Doc  │────▶│  Chunk Text  │────▶│  Embed &  │
│  Trigger    │     │  (Lambda)   │     │  (Lambda)    │     │  Store    │
└─────────────┘     └─────────────┘     └──────────────┘     │  (ECS)   │
                          │                    │              └───────────┘
                          ▼                    ▼
                    ┌─────────────┐     ┌──────────────┐
                    │  Error:     │     │  Error:      │
                    │  DLQ + SNS  │     │  Retry x3    │
                    └─────────────┘     └──────────────┘
```

**Why Step Functions over SQS-triggered Lambda?**
- Visual debugging: See exactly where a pipeline failed
- Built-in retry with exponential backoff per step
- Parallel execution: Chunk + embed multiple documents simultaneously
- Wait states: Pause for human review on sensitive documents
- Cost: $25/million state transitions (much cheaper than managing SQS + Lambda error handling)

## Architecture Diagram

```
                           ┌──────────────────┐
                           │   CloudFront      │
                           │   (CDN + WAF)     │
                           └────────┬─────────┘
                                    │
                           ┌────────▼─────────┐
                           │   API Gateway     │
                           │   (REST + WSS)    │
                           └────────┬─────────┘
                                    │
                    ┌───────────────┼───────────────┐
                    │               │               │
           ┌────────▼──────┐ ┌─────▼──────┐ ┌──────▼───────┐
           │  ECS Fargate  │ │  Lambda    │ │ Step Funcs   │
           │  (Inference)  │ │ (Lightweight│ │ (Ingestion)  │
           │               │ │  Ops)      │ │              │
           │  - Query API  │ │ - Health   │ │ - Parse      │
           │  - Streaming  │ │ - Webhooks │ │ - Chunk      │
           │  - Reranking  │ │ - Notify   │ │ - Embed      │
           └───────┬───────┘ └────────────┘ └──────┬───────┘
                   │                                │
                   └────────────┬───────────────────┘
                                │
                   ┌────────────▼────────────┐
                   │     RDS PostgreSQL      │
                   │     + pgvector          │
                   │                         │
                   │  - db.r6g.xlarge        │
                   │  - Multi-AZ             │
                   │  - Read replicas        │
                   └────────────┬────────────┘
                                │
                   ┌────────────▼────────────┐
                   │     S3                  │
                   │  - Raw documents        │
                   │  - Processed chunks     │
                   │  - Model artifacts      │
                   └─────────────────────────┘
```

## RDS PostgreSQL Configuration

### Instance Sizing

| Workload | Instance | vCPU | RAM | Storage | Cost/mo |
|----------|----------|------|-----|---------|---------|
| Dev/Test | db.t3.medium | 2 | 4GB | 50GB gp3 | ~$70 |
| Production | db.r6g.xlarge | 4 | 32GB | 500GB gp3 | ~$350 |
| High Scale | db.r6g.2xlarge | 8 | 64GB | 1TB io2 | ~$700 |

### pgvector Index Tuning

```sql
-- Production HNSW settings
-- ef_construction: Build-time quality (higher = better recall, slower inserts)
-- m: Graph connectivity (higher = better recall, more memory)
ALTER INDEX idx_chunks_embedding_hnsw SET (ef_construction = 128);

-- Query-time settings
-- ef_search: Search quality (higher = better recall, slower queries)
SET hnsw.ef_search = 100;  -- Production (40 for dev)

-- Monitoring index health
SELECT
    indexname,
    pg_size_pretty(pg_relation_size(indexname::regclass)) as index_size,
    idx_scan as scans,
    idx_tup_read as tuples_read
FROM pg_stat_user_indexes
WHERE tablename = 'document_chunks';
```

### EXPLAIN ANALYZE Reference

```sql
-- Typical vector search query plan
EXPLAIN (ANALYZE, BUFFERS, FORMAT TEXT)
SELECT id, content, embedding <=> '[0.1, 0.2, ...]'::vector AS distance
FROM document_chunks
WHERE metadata @> '{"department": "engineering"}'::jsonb
ORDER BY embedding <=> '[0.1, 0.2, ...]'::vector
LIMIT 5;

-- Expected output:
-- Limit (cost=0.42..12.87 rows=5)
--   -> Index Scan using idx_chunks_embedding_hnsw on document_chunks
--        Order By: (embedding <=> '[...]'::vector)
--        Filter: (metadata @> '{"department": "engineering"}'::jsonb)
--        Rows Removed by Filter: 12
--        Buffers: shared hit=847
-- Planning Time: 0.3ms
-- Execution Time: 14.7ms
```

## CloudWatch Monitoring

### Custom Metrics Dashboard

```python
# Metrics pushed from the application
METRICS = {
    "docuforge/query_latency_p50": "Milliseconds",
    "docuforge/query_latency_p95": "Milliseconds",
    "docuforge/query_latency_p99": "Milliseconds",
    "docuforge/token_usage_prompt": "Count",
    "docuforge/token_usage_completion": "Count",
    "docuforge/retrieval_hit_rate": "Percent",
    "docuforge/rerank_improvement": "Percent",
    "docuforge/error_rate": "Percent",
    "docuforge/cache_hit_rate": "Percent",
}
```

### Alarms

| Alarm | Threshold | Action |
|-------|-----------|--------|
| High Latency | p95 > 3000ms for 5min | SNS → PagerDuty |
| Error Spike | Error rate > 5% for 3min | SNS → Slack |
| DB Connections | > 80% pool used | Auto-scale read replicas |
| Memory Pressure | ECS memory > 85% | Scale out tasks |

## Cost Estimation (Monthly)

| Component | Dev | Production | High Scale |
|-----------|-----|------------|------------|
| ECS Fargate (2 tasks) | $60 | $240 | $960 |
| RDS PostgreSQL | $70 | $350 | $700 |
| S3 (100GB) | $2 | $10 | $50 |
| CloudWatch | $5 | $20 | $50 |
| API Gateway | $3 | $15 | $60 |
| Step Functions | $1 | $5 | $25 |
| **Total** | **~$141** | **~$640** | **~$1,845** |

## Terraform Structure

```
infra/terraform/
├── main.tf           # Provider, backend config
├── vpc.tf            # VPC, subnets, security groups
├── ecs.tf            # ECS cluster, task definitions, services
├── rds.tf            # PostgreSQL with pgvector
├── lambda.tf         # Lightweight functions
├── step_functions.tf # Ingestion pipeline
├── monitoring.tf     # CloudWatch dashboards + alarms
├── variables.tf      # Input variables
└── outputs.tf        # Resource ARNs and endpoints
```
