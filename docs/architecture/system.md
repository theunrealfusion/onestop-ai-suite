# System Architecture

Overall architecture of the OneStop-AI-Suite platform.

---

## High-Level Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            OneStop-AI-Suite Platform                          │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────┐  │
│  │   Clients    │    │   Clients    │    │   Clients    │    │  Clients │  │
│  │  (Web/UI)    │    │  (Mobile)    │    │   (API)      │    │  (CLI)   │  │
│  └──────┬───────┘    └──────┬───────┘    └──────┬───────┘    └────┬─────┘  │
│         │                   │                   │                   │        │
│         └───────────────────┼───────────────────┼───────────────────┘        │
│                             ▼                   ▼                            │
│                    ┌─────────────────────────────────────┐                   │
│                    │         API Gateway / Load Balancer  │                   │
│                    │         (Nginx / Envoy / ALB)        │                   │
│                    └─────────────────────┬────────────────┘                   │
│                                          │                                     │
│          ┌──────────────────────────────┼──────────────────────────────┐      │
│          ▼                              ▼                              ▼      │
│  ┌─────────────────┐          ┌─────────────────┐          ┌─────────────────┐ │
│  │   RAG Service   │          │  Agent Service  │          │  Eval Service   │ │
│  │  (FastAPI)      │          │  (FastAPI)      │          │  (Background)   │ │
│  └────────┬────────┘          └────────┬────────┘          └────────┬────────┘ │
│           │                            │                            │           │
│           └────────────────────────────┼────────────────────────────┘           │
│                                        ▼                                        │
│  ┌─────────────────────────────────────────────────────────────────────────┐   │
│  │                        Shared Core Layer                                 │   │
│  │  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────────┐   │   │
│  │  │  LLM        │ │  Embedding  │ │  Vector     │ │  Tool           │   │   │
│  │  │  Providers  │ │  Providers  │ │  Stores     │ │  Registry       │   │   │
│  │  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────────┘   │   │
│  └─────────────────────────────────────────────────────────────────────────┘   │
│                                        │                                        │
│          ┌─────────────────────────────┼─────────────────────────────┐         │
│          ▼                             ▼                             ▼         │
│  ┌───────────────┐            ┌───────────────┐            ┌───────────────┐  │
│  │  PostgreSQL   │            │     Redis     │            │  Vector DB    │  │
│  │  (Metadata,   │            │  (Cache,      │            │  (Chroma/     │  │
│  │   Traces,     │            │   Sessions,   │            │   Pinecone/   │  │
│  │   Evals)      │            │   Rate Limit) │            │   Qdrant)     │  │
│  └───────────────┘            └───────────────┘            └───────────────┘  │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## Component Details

### API Gateway

**Responsibilities:**
- TLS termination
- Request routing
- Rate limiting
- Authentication/Authorization
- Request/Response transformation
- Load balancing

**Technology Options:**
- Nginx + Lua (simple)
- Envoy Proxy (advanced)
- AWS ALB / GCP Load Balancer (managed)
- Kong / Traefik (API management)

### RAG Service

**Endpoints:**
- `POST /documents` - Ingest documents
- `POST /query` - Query RAG
- `POST /query/stream` - Streaming response
- `GET /documents` - List documents

**Internal Components:**
```
RAG Service
├── DocumentProcessor    # Chunking, extraction
├── EmbeddingProvider    # Multi-provider embeddings
├── VectorStore          # Abstraction over Chroma/Pinecone/Qdrant
├── RetrievalStrategies  # Dense, HyDE, Hybrid, Multi-query
├── Reranker             # Cross-encoder re-ranking
├── GenerationEngine     # LLM response generation
└── CitationManager      # Source tracking
```

### Agent Service

**Endpoints:**
- `POST /agents/task` - Run agent task
- `POST /agents/stream` - Streaming agent execution
- `GET /agents/trajectories` - View execution history

**Internal Components:**
```
Agent Service
├── AgentRegistry        # Agent definitions
├── ToolRegistry         # Available tools
├── Planner              # Task decomposition
├── Executor             # Step execution
├── MemoryManager        # Short/Long-term memory
├── Critic               # Self-evaluation
└── TrajectoryRecorder   # Execution tracing
```

### Evaluation Service

**Background Jobs:**
- Scheduled RAGAS evaluations
- Agent benchmark runs
- A/B test analysis
- Drift detection
- Report generation

---

## Data Flow

### Document Ingestion Flow

```
Client → API Gateway → RAG Service
                    │
                    ▼
           ┌─────────────────┐
           │ DocumentProcessor│
           │ • Extract text   │
           │ • Chunk          │
           │ • Enrich metadata│
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ EmbeddingProvider│
           │ • Batch embed    │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ VectorStore     │
           │ • Upsert vectors │
           │ • Store metadata │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ PostgreSQL      │
           │ • Document rec  │
           │ • Chunk records │
           └─────────────────┘
```

### Query Flow

```
Client → API Gateway → RAG Service
                    │
                    ▼
           ┌─────────────────┐
           │ Query Analyzer  │
           │ • Classify type │
           │ • Select strategy│
           └────────┬────────┘
                    │
         ┌──────────┼──────────┐
         ▼          ▼          ▼
    ┌────────┐ ┌────────┐ ┌────────┐
    │ Dense  │ │ HyDE   │ │ Hybrid │
    │Retrieve│ │Retrieve│ │Retrieve│
    └────┬───┘ └────┬───┘ └────┬───┘
         │          │          │
         └──────────┼──────────┘
                    ▼
           ┌─────────────────┐
           │ Reranker        │
           │ • Cross-encoder │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ Context Builder │
           │ • Format chunks │
           │ • Add citations │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ GenerationEngine│
           │ • LLM call      │
           │ • Stream/return │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ Response        │
           │ • Answer        │
           │ • Citations     │
           │ • Metrics       │
           └─────────────────┘
```

### Agent Execution Flow

```
Client → API Gateway → Agent Service
                    │
                    ▼
           ┌─────────────────┐
           │ Planner         │
           │ • Decompose task│
           │ • Create plan   │
           └────────┬────────┘
                    │
         ┌──────────┼──────────┐
         ▼          ▼          ▼
    ┌────────┐ ┌────────┐ ┌────────┐
    │Research│ │ Coder  │ │ Critic │
    │ Agent  │ │ Agent  │ │ Agent  │
    └────┬───┘ └────┬───┘ └────┬───┘
         │          │          │
         └──────────┼──────────┘
                    ▼
           ┌─────────────────┐
           │ Synthesizer     │
           │ • Combine       │
           │ • Resolve       │
           └────────┬────────┘
                    │
                    ▼
           ┌─────────────────┐
           │ TrajectoryRecorder│
           │ • Log steps      │
           │ • Store results  │
           └─────────────────┘
```

---

## Scaling Strategy

### Horizontal Scaling

| Component | Scaling Approach |
|-----------|------------------|
| API Gateway | Add replicas, L7 load balancing |
| RAG Service | Stateless, add replicas, connection pooling |
| Agent Service | Stateful (Redis sessions), sticky sessions or session affinity |
| Vector DB | Read replicas, sharding by namespace |
| PostgreSQL | Read replicas, connection pooling (PgBouncer) |
| Redis | Cluster mode, sentinel for HA |

### Resource Requirements (Estimated)

| Component | CPU | Memory | Storage | Replicas |
|-----------|-----|--------|---------|----------|
| API Gateway | 0.5 | 512MB | 1GB | 3+ |
| RAG Service | 2 | 4GB | 10GB | 3-10 |
| Agent Service | 2 | 4GB | 10GB | 3-10 |
| Evaluation | 4 | 8GB | 50GB | 1-2 (batch) |
| PostgreSQL | 4 | 16GB | 500GB | Primary + 2 replicas |
| Redis | 2 | 8GB | 20GB | Cluster 6 nodes |
| Vector DB | 8 | 32GB | 1TB | 3+ (depends on index size) |

---

## Failure Modes & Mitigations

| Failure | Detection | Mitigation |
|---------|-----------|------------|
| LLM API down | Health checks, error rates | Circuit breaker, fallback model, cached responses |
| Vector DB down | Health checks, query latency | Read from replica, keyword fallback, degraded mode |
| Database down | Connection errors | Read replicas, connection pooling, retry logic |
| Redis down | Connection errors | In-memory fallback, disable caching |
| High latency | P99 > threshold | Auto-scaling, cache warming, query optimization |
| Quality drop | Faithfulness < 0.7 | Alert, fallback to simpler pipeline, human review |
| Cost spike | Daily cost > budget | Model routing, aggressive caching, rate limiting |

---

## Security Boundaries

```
┌─────────────────────────────────────────────────────────────────┐
│                        Trust Zones                               │
├─────────────────────────────────────────────────────────────────┤
│                                                                 │
│  ┌─────────────────────────────────────────────────────────┐   │
│  │                    PUBLIC ZONE                           │   │
│  │  • API Gateway (WAF, DDoS protection)                   │   │
│  │  • Rate limiting, auth                                   │   │
│  └──────────────────────────┬──────────────────────────────┘   │
│                             │                                    │
│  ┌──────────────────────────┴──────────────────────────────┐   │
│  │                   APPLICATION ZONE                       │   │
│  │  • RAG Service, Agent Service, Eval Service             │   │
│  │  • No direct DB access, only via services               │   │
│  └──────────────────────────┬──────────────────────────────┘   │
│                             │                                    │
│  ┌──────────────────────────┴──────────────────────────────┐   │
│  │                     DATA ZONE                            │   │
│  │  • PostgreSQL (encrypted, authenticated)                │   │
│  │  • Redis (authenticated, TLS)                           │   │
│  │  • Vector DB (authenticated, network isolated)          │   │
│  └─────────────────────────────────────────────────────────┘   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

---

## Deployment Topologies

### Development
```
docker-compose.yml
├── postgres (single)
├── redis (single)
├── chromadb (single)
├── api (with reload)
└── worker (single)
```

### Staging
```
k8s/staging/
├── Deployment: api (3 replicas)
├── Deployment: worker (2 replicas)
├── StatefulSet: postgres (primary + 1 replica)
├── Deployment: redis (sentinel)
├── Deployment: chromadb
├── Ingress: nginx
└── ConfigMap/Secrets
```

### Production
```
k8s/production/
├── Deployment: api (5-20 replicas, HPA)
├── Deployment: worker (3-10 replicas, HPA)
├── StatefulSet: postgres (primary + 2 replicas)
├── StatefulSet: redis (cluster 6 nodes)
├── Deployment: vector-db (managed or 3+ replicas)
├── Ingress: nginx + cert-manager
├── ServiceMonitor: prometheus
├── PodDisruptionBudget: all
├── NetworkPolicy: all
└── ConfigMap/Secrets (external secrets operator)
```

---

## Technology Decisions

| Area | Choice | Rationale |
|------|--------|-----------|
| API Framework | FastAPI | Async, OpenAPI, Pydantic, performance |
| ORM | SQLAlchemy 2.0 | Async, type-safe, mature |
| Vector DB | ChromaDB (dev), Pinecone/Qdrant (prod) | Easy start, scalable options |
| Cache | Redis | Standard, clustering, persistence |
| Message Queue | Redis Streams / Celery | Simple, integrated with Redis |
| Monitoring | Prometheus + Grafana | Industry standard, Kubernetes native |
| Tracing | OpenTelemetry + Jaeger | Vendor neutral, auto-instrumentation |
| Logging | Structlog + JSON | Structured, parseable, correlated |
| CI/CD | GitHub Actions | Integrated, flexible, free for public |
| Container | Docker multi-stage | Small images, security, caching |
| Orchestration | Kubernetes | Standard, scalable, cloud-agnostic |