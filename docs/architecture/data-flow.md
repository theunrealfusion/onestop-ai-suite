# Data Flow Architecture

Detailed data flow diagrams and descriptions for OneStop-AI-Suite.

---

## Document Ingestion Pipeline

### Batch Ingestion

```
┌─────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌──────────────┐     ┌────────────┐
│  Files  │────▶│  File Queue  │────▶│  Extractor  │────▶│  Chunker     │────▶│  Embedder    │────▶│  Vector DB   │
│  (S3/   │     │  (Redis/     │     │  (Unstruct/ │     │  (Recursive  │     │  (Batch API) │     │  (Upsert)    │
│  Local) │     │  Kafka)      │     │  pypdf/     │     │  Character)  │     │              │     │              │
└─────────┘     └──────────────┘     │  docx)      │     └─────────────┘     └──────────────┘     └────────────┘
                                     └─────────────┘              │                    │                │
                                                                  ▼                    ▼                ▼
                                                        ┌─────────────────┐     ┌──────────────┐     ┌────────────┐
                                                        │  Metadata DB    │     │  Embedding     │     │  Search      │
                                                        │  (PostgreSQL)   │     │  Cache (Redis) │     │  Index       │
                                                        │  • Document     │     │  • Query embed │     │  • HNSW/IVF  │
                                                        │  • Chunks       │     │  • Doc embed   │     │  • Metadata  │
                                                        │  • Status       │     └──────────────┘     └────────────┘
                                                        └─────────────────┘
```

### Stream Ingestion (Real-time)

```
┌─────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐
│  Webhook│────▶│  Stream Proc │────▶│  Extractor  │────▶│  Chunker     │────▶│  Vector DB   │
│  /API   │     │  (Flink/     │     │  (Fast)     │     │  (Small      │     │  (Async      │
│         │     │  Kafka       │     │             │     │  chunks)     │     │  upsert)     │
└─────────┘     │  Streams)    │     └─────────────┘     └─────────────┘     └────────────┘
                └──────────────┘              │                 │               │
                                              ▼                 ▼               ▼
                                     ┌─────────────────┐ ┌──────────────┐ ┌────────────┐
                                     │  Notify/        │ │  Embedding   │ │  Invalidate│
                                     │  Webhook        │ │  Cache       │ │  Query     │
                                     └─────────────────┘ └──────────────┘ └────────────┘
```

---

## Query Processing Pipeline

### Standard RAG Query

```
┌─────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐     ┌─────────────────┐
│  Query  │────▶│  Query       │────▶│  Strategy   │────▶│  Retriever   │────▶│  Re-ranker   │────▶│  Context       │
│  Input  │     │  Analyzer    │     │  Selector   │     │  (Multi-     │     │  (Cross-     │     │  Builder       │
│         │     │  • Classify  │     │  • Dense    │     │   strategy)  │     │   encoder)   │     │  • Format      │
│         │     │  • Route     │     │  • HyDE     │     │  • Vector    │     │  • Score     │     │  • Cite        │
│         │     │  • Params    │     │  • Hybrid   │     │  • BM25      │     │  • Top-K     │     │  • Truncate    │
└─────────┘     └──────────────┘     └─────────────┘     └──────────────┘     └────────────┘     └────────┬────────┘
                                                                                                          │
                                                                                                          ▼
                                                                                                 ┌─────────────────┐
                                                                                                 │  LLM Generator  │
                                                                                                 │  • Prompt build │
                                                                                                 │  • Stream/Block │
                                                                                                 │  • Tokens       │
                                                                                                 └────────┬────────┘
                                                                                                          │
                                                                                                          ▼
                                                                                                 ┌─────────────────┐
                                                                                                 │  Response       │
                                                                                                 │  Formatter      │
                                                                                                 │  • Answer       │
                                                                                                 │  • Citations    │
                                                                                                 │  • Metrics      │
                                                                                                 │  • Confidence   │
                                                                                                 └─────────────────┘
```

### Agent Query (Multi-step)

```
┌─────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐     ┌─────────────────┐
│  Task   │────▶│  Planner     │────▶│  Task Queue │────▶│  Executor    │────▶│  Tool        │────▶│  State         │
│  Input  │     │  • Decompose │     │  (Priority) │     │  (Loop)      │     │  Registry    │     │  Manager       │
│         │     │  • Depend    │     │  • Order    │     │  • Next step │     │  • Execute   │     │  • Working mem │
│         │     │  • Assign    │     │  • Status   │     │  • Observe   │     │  • Observe   │     │  • Long-term   │
└─────────┘     └──────────────┘     └─────────────┘     └──────────────┘     └────────────┘     └────────┬────────┘
                                                                                                          │
                                              ┌───────────────────────────────────────────────────────────┘
                                              ▼
                                     ┌─────────────────┐
                                     │  Critic /       │
                                     │  Evaluator      │
                                     │  • Score        │
                                     │  • Feedback     │
                                     │  • Revise?      │
                                     └────────┬────────┘
                                              │
                                 ┌────────────┴────────────┐
                                 ▼                         ▼
                          ┌─────────────┐           ┌─────────────┐
                          │  REVISE     │           │  COMPLETE   │
                          │  • Re-plan  │           │  • Synthesize│
                          │  • Re-exec  │           │  • Format   │
                          └─────────────┘           └─────────────┘
```

---

## Evaluation Data Flow

### Automated Evaluation

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐     ┌─────────────────┐
│  Test Set   │────▶│  Pipeline    │────▶│  System     │────▶│  Collect     │────▶│  RAGAS /     │────▶│  Results       │
│  (Golden)   │     │  Runner      │     │  Under Test │     │  Outputs     │     │  AgentBench  │     │  Store         │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘     └────────────┘     └─────────────────┘
       │                                                                                                                   │
       │              ┌───────────────────────────────────────────────────────────────────────────────────────────────┘
       ▼              ▼
┌─────────────────┐     ┌─────────────────┐
│  Drift          │     │  Alerting       │
│  Detector       │     │  (Prometheus/   │
│  • Distribution │     │  PagerDuty)     │
│  • Threshold    │     └─────────────────┘
└─────────────────┘
```

---

## Monitoring & Observability Flow

### Request Tracing

```
Client Request
     │
     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Distributed Trace (OpenTelemetry)                     │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Span: api_gateway.request (10ms)                                            │
│  │                                                                           │
│  ├─ Span: auth.verify (2ms)                                                  │
│  │                                                                           │
│  ├─ Span: rag_service.query (245ms)                                          │
│  │  │                                                                        │
│  │  ├─ Span: query_analyzer.classify (15ms)                                 │
│  │  │                                                                        │
│  │  ├─ Span: retriever.search (120ms)                                       │
│  │  │  │                                                                     │
│  │  │  ├─ Span: embedding.generate (30ms)                                   │
│  │  │  ├─ Span: vector_db.query (80ms)                                      │
│  │  │  └─ Span: reranker.score (10ms)                                       │
│  │  │                                                                        │
│  │  ├─ Span: context_builder.format (5ms)                                   │
│  │  │                                                                        │
│  │  └─ Span: llm.generate (100ms)                                           │
│  │     │                                                                     │
│  │     ├─ Span: llm.call (95ms)                                             │
│  │     └─ Span: tokens.count (5ms)                                          │
│  │                                                                           │
│  └─ Span: response.format (3ms)                                             │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
     │
     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│                         Metrics Collection (Prometheus)                       │
├──────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  Counter:   rag_requests_total{status="success", endpoint="/query"}         │
│  Histogram: rag_request_latency_seconds{endpoint="/query"}                  │
│  Histogram: rag_faithfulness_score                                          │
│  Histogram: rag_tokens_used{model="gpt-4o-mini", type="input"}             │
│  Gauge:     rag_active_requests                                             │
│  Counter:   rag_errors_total{type="timeout"}                                │
│                                                                              │
└──────────────────────────────────────────────────────────────────────────────┘
```

---

## Caching Strategy

### Multi-Level Cache

```
┌─────────────────────────────────────────────────────────────────┐
│                      Cache Hierarchy                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  L1: In-Memory (Process)        │ TTL: 5min  │ Size: 100MB     │
│  ────────────────────────────── │            │                 │
│  • Query embeddings             │            │                 │
│  • Recent retrievals            │            │                 │
│  • Compiled prompts             │            │                 │
│                                 │            │                 │
│  L2: Redis (Distributed)        │ TTL: 1hr   │ Size: 10GB      │
│  ────────────────────────────── │            │                 │
│  • Query → Answer cache         │            │                 │
│  • Embedding cache              │            │                 │
│  • Session state                │            │                 │
│  • Rate limit counters          │            │                 │
│                                 │            │                 │
│  L3: Vector DB (Persistent)     │ TTL: ∞     │ Size: 1TB+      │
│  ────────────────────────────── │            │                 │
│  • Document embeddings          │            │                 │
│  • Chunk metadata               │            │                 │
│                                 │            │                 │
│  L4: PostgreSQL (Source of      │ TTL: ∞     │ Size: 500GB     │
│      Truth)                     │            │                 │
│  ────────────────────────────── │            │                 │
│  • Documents                    │            │                 │
│  • Chunks                       │            │                 │
│  • Evaluation results           │            │                 │
│                                 │            │                 │
└─────────────────────────────────────────────────────────────────┘
```

### Cache Invalidation

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Document   │────▶│  Invalidation│────▶│  Pub/Sub    │────▶│  Cache       │
│  Update     │     │  Event       │     │  (Redis     │     │  Consumers   │
│  (Ingest/   │     │  • doc_id    │     │  Channels)  │     │  • L1: Clear │
│  Delete)    │     │  • version   │     │             │     │  • L2: DEL   │
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
```

---

## Async Processing Flows

### Background Job Queue

```
┌─────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐     ┌────────────┐
│  API      │────▶│  Job Queue   │────▶│  Worker     │────▶│  Progress    │────▶│  Result      │
│  Enqueue  │     │  (Redis      │     │  Pool       │     │  Tracker     │     │  Store       │
│  Job      │     │  Streams)    │     │  (Celery/   │     │  (Redis      │     │  (Postgres/  │
│           │     │  • Priority  │     │  Custom)    │     │  Hash)       │     │  S3)         │
└─────────┘     └──────────────┘     └─────────────┘     └──────────────┘     └────────────┘
      │               │                  │                  │                   │
      │               │                  ▼                  ▼                   ▼
      │               │         ┌─────────────────┐ ┌──────────────┐ ┌─────────────────┐
      │               │         │  Job Types      │ │  Status      │ │  Retry Policy │
      │               │         │  • Ingest       │ │  • Pending   │ │  • Exponential│
      │               │         │  • Evaluate     │ │  • Running   │ │  • Max 3      │
      │               │         │  • Report       │ │  • Success   │ │  • Dead letter│
      │               │         │  • Export       │ │  • Failed    │ │  • Alert      │
      │               │         └─────────────────┘ └──────────────┘ └─────────────────┘
      │               │
      ▼               ▼
┌─────────────────────────────────────────────────────────────────┐
│                    Job Monitoring                                │
├─────────────────────────────────────────────────────────────────┤
│  • Queue depth per priority                                      │
│  • Worker utilization                                            │
│  • Job duration percentiles                                      │
│  • Failure rate by type                                          │
│  • Dead letter queue size                                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Lineage

### End-to-End Tracking

```
Document Ingestion          Query Processing            Evaluation
┌─────────────────┐         ┌─────────────────┐         ┌─────────────────┐
│ doc_id: uuid    │         │ query_id: uuid  │         │ eval_id: uuid   │
│ chunks: [ids]   │────────▶│ retrieved: [ids]│────────▶│ test_case_id    │
│ embeddings: v   │         │ reranked: [ids] │         │ metrics: {...}  │
│ metadata: {...} │         │ answer: str     │         │ drift: bool     │
└─────────────────┘         └─────────────────┘         └─────────────────┘
        │                           │                           │
        └───────────────────────────┼───────────────────────────┘
                                    ▼
                         ┌─────────────────┐
                         │  Lineage Graph  │
                         │  (Neo4j/Graph)  │
                         │  • Doc→Chunk    │
                         │  • Chunk→Query  │
                         │  • Query→Eval   │
                         │  • Impact analy │
                         └─────────────────┘
```

---

## Event Sourcing (Optional)

### Event Store

```
┌─────────────┐     ┌──────────────┐     ┌─────────────┐     ┌──────────────┐
│  Commands   │────▶│  Aggregate   │────▶│  Events     │────▶│  Event Store │
│  • Ingest   │     │  (Document)  │     │  • Ingested │     │  (Append-    │
│  • Update   │     │  • State     │     │  • Chunked  │     │   only log)  │
│  • Delete   │     │  • Version   │     │  • Embedded │     │  • Kafka/    │
│  • Query    │     │              │     │  • Queried  │     │    PostgreSQL│
└─────────────┘     └──────────────┘     └─────────────┘     └──────────────┘
                                                      │
                                                      ▼
                                             ┌─────────────────┐
                                             │  Projections    │
                                             │  • Search Index │
                                             │  • Analytics    │
                                             │  • Audit Log    │
                                             └─────────────────┘
```