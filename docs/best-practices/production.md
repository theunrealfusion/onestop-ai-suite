# Production Best Practices

Best practices for deploying and operating RAG and agentic AI systems in production.

---

## Infrastructure

### Containerization

**Multi-stage Docker Build:**
```dockerfile
# Build stage
FROM python:3.11-slim AS builder
RUN pip install --user -r requirements.txt

# Runtime stage
FROM python:3.11-slim
COPY --from=builder /root/.local /root/.local
ENV PATH=/root/.local/bin:$PATH
USER 1000
```

**Best Practices:**
- Use distroless or slim base images
- Pin all dependencies (including transitive)
- Scan for vulnerabilities (Trivy, Grype)
- Run as non-root user
- Health checks for all services

### Orchestration (Kubernetes)

**Deployment:**
```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: rag-api
spec:
  replicas: 3
  selector:
    matchLabels:
      app: rag-api
  template:
    spec:
      containers:
      - name: api
        image: your-registry/rag-api:v1.2.3
        ports:
        - containerPort: 8000
        resources:
          requests:
            memory: "1Gi"
            cpu: "500m"
          limits:
            memory: "2Gi"
            cpu: "1000m"
        envFrom:
        - secretRef:
            name: rag-secrets
        livenessProbe:
          httpGet:
            path: /health
            port: 8000
          initialDelaySeconds: 30
          periodSeconds: 10
        readinessProbe:
          httpGet:
            path: /health/ready
            port: 8000
          initialDelaySeconds: 10
          periodSeconds: 5
```

**HPA (Horizontal Pod Autoscaler):**
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: rag-api-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: rag-api
  minReplicas: 3
  maxReplicas: 20
  metrics:
  - type: Resource
    resource:
      name: cpu
      target:
        type: Utilization
        averageUtilization: 70
  - type: Pods
    pods:
      metric:
        name: http_requests_per_second
      target:
        type: AverageValue
        averageValue: "100"
```

### Vector Database Scaling

**ChromaDB:**
- Use persistent volume for data
- Consider managed Chroma for production
- Monitor memory usage (loads all in RAM)

**Pinecone/Qdrant/Weaviate:**
- Use managed services for production
- Configure appropriate pod sizing
- Enable compression for large indexes
- Set up read replicas for query throughput

---

## Configuration Management

### Environment-Based Config

```python
# config.py
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    ENVIRONMENT: str = "development"
    
    # Database
    DATABASE_URL: str
    DATABASE_POOL_SIZE: int = 10
    
    # Redis
    REDIS_URL: str
    
    # LLM
    OPENAI_API_KEY: str
    DEFAULT_MODEL: str = "gpt-4o-mini"
    
    # Feature flags
    ENABLE_HYDE: bool = True
    ENABLE_RERANKING: bool = True
    
    class Config:
        env_file = ".env"
        case_sensitive = True

settings = Settings()
```

### Secrets Management

- **Never** commit secrets to git
- Use: AWS Secrets Manager, HashiCorp Vault, Kubernetes Secrets, Doppler, 1Password
- Rotate keys regularly (90 days)
- Different keys per environment

```bash
# Kubernetes secrets
kubectl create secret generic rag-secrets \
  --from-literal=OPENAI_API_KEY=$OPENAI_API_KEY \
  --from-literal=DATABASE_PASSWORD=$DB_PASS
```

---

## Observability

### Structured Logging

```python
import structlog
import logging

structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.UnicodeDecoder(),
        structlog.processors.JSONRenderer()
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    cache_logger_on_first_use=True,
)

logger = structlog.get_logger()

# Usage
logger.info("query_processed", 
    query_id="abc123",
    latency_ms=245,
    tokens_used={"input": 123, "output": 456},
    strategy="hybrid",
    num_chunks=5
)
```

### Distributed Tracing

```python
from opentelemetry import trace
from opentelemetry.exporter.jaeger import JaegerExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

trace.set_tracer_provider(TracerProvider())
jaeger = JaegerExporter(agent_host_name="jaeger", agent_port=6831)
trace.get_tracer_provider().add_span_processor(BatchSpanProcessor(jaeger))

tracer = trace.get_tracer(__name__)

# In your code
with tracer.start_as_current_span("rag_query") as span:
    span.set_attribute("query.length", len(query))
    span.set_attribute("strategy", strategy)
    
    with tracer.start_as_current_span("retrieve"):
        docs = retrieve(query)
    
    with tracer.start_as_current_span("generate"):
        answer = generate(query, docs)
```

### Metrics (Prometheus)

```python
from prometheus_client import Counter, Histogram, Gauge

REQUEST_COUNT = Counter('rag_requests_total', 'Total requests', ['status', 'endpoint'])
REQUEST_LATENCY = Histogram('rag_request_latency_seconds', 'Request latency', ['endpoint'])
ACTIVE_REQUESTS = Gauge('rag_active_requests', 'Active requests')
TOKEN_USAGE = Counter('rag_tokens_total', 'Token usage', ['model', 'type'])
QUALITY_SCORES = Histogram('rag_quality_score', 'Quality metrics', ['metric'])

# Usage
REQUEST_COUNT.labels(status='success', endpoint='/query').inc()
REQUEST_LATENCY.labels(endpoint='/query').observe(0.245)
TOKEN_USAGE.labels(model='gpt-4o-mini', type='input').inc(123)
QUALITY_SCORES.labels(metric='faithfulness').observe(0.92)
```

### Dashboards (Grafana)

Key panels:
1. **Request Volume**: Rate, latency percentiles
2. **Error Rates**: By type, endpoint
3. **Quality Trends**: Faithfulness, relevancy over time
4. **Cost Tracking**: $/request, $/day, by model
5. **Resource Usage**: CPU, memory, GPU
6. **Queue Depth**: Async task queue length

---

## Reliability

### Circuit Breakers

```python
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta

@dataclass
class CircuitState:
    failures: int = 0
    last_failure: datetime = None
    open: bool = False

class CircuitBreaker:
    def __init__(self, failure_threshold=5, recovery_timeout=60):
        self.state = CircuitState()
        self.failure_threshold = failure_threshold
        self.recovery_timeout = recovery_timeout
    
    async def call(self, func, *args, **kwargs):
        if self.state.open:
            if datetime.now() - self.state.last_failure > timedelta(seconds=self.recovery_timeout):
                self.state.open = False  # Half-open
                self.state.failures = 0
            else:
                raise CircuitOpenError()
        
        try:
            result = await func(*args, **kwargs)
            self.state.failures = 0
            return result
        except Exception as e:
            self.state.failures += 1
            self.state.last_failure = datetime.now()
            if self.state.failures >= self.failure_threshold:
                self.state.open = True
            raise
```

### Retry Policies

```python
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

@retry(
    wait=wait_exponential(multiplier=1, min=2, max=30),
    stop=stop_after_attempt(3),
    retry=retry_if_exception_type((ConnectionError, TimeoutError)),
    reraise=True
)
async def robust_llm_call(messages: List[Dict]) -> str:
    return await llm.ainvoke(messages)
```

### Graceful Degradation

```python
async def query_with_fallback(query: str) -> Answer:
    try:
        # Try full RAG pipeline
        return await full_rag_pipeline(query)
    except VectorDBError:
        logger.warning("Vector DB down, using keyword search")
        return await keyword_search_fallback(query)
    except LLMAPIError:
        logger.warning("Primary LLM down, trying backup")
        return await backup_llm_fallback(query)
    except Exception as e:
        logger.error(f"All fallbacks failed: {e}")
        return Answer(
            text="Service temporarily unavailable",
            confidence=0.0,
            fallback=True
        )
```

---

## Security

### API Security

```python
# Rate limiting
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address

limiter = Limiter(key_func=get_remote_address)
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

@app.post("/query")
@limiter.limit("10/minute")
async def query(request: Request, q: QueryRequest):
    ...

# Input validation
class SafeQuery(BaseModel):
    query: str = Field(..., max_length=5000)
    
    @field_validator('query')
    def validate_query(cls, v):
        # Block injection attempts
        forbidden = ['<script', 'eval(', 'exec(', 'import os', 'subprocess']
        if any(f in v.lower() for f in forbidden):
            raise ValueError("Invalid query")
        return v
```

### Data Protection

- Encrypt data at rest (database, vector store)
- TLS for all network communication
- PII detection and redaction in logs
- Audit logging for all data access

```python
# PII redaction in logs
import re

PII_PATTERNS = {
    'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
    'phone': re.compile(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b'),
    'ssn': re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
    'credit_card': re.compile(r'\b\d{4}[- ]?\d{4}[- ]?\d{4}[- ]?\d{4}\b'),
}

def redact_pii(text: str) -> str:
    for label, pattern in PII_PATTERNS.items():
        text = pattern.sub(f'[REDACTED_{label.upper()}]', text)
    return text
```

---

## Deployment Strategies

### Blue-Green Deployment

```bash
# Deploy to green environment
kubectl apply -f k8s/green/

# Test green
curl https://green.api.example.com/health

# Switch traffic
kubectl patch service api-service -p '{"spec":{"selector":{"version":"green"}}}'

# Monitor, then decommission blue
```

### Canary Deployment

```yaml
# Istio VirtualService for canary
apiVersion: networking.istio.io/v1beta1
kind: VirtualService
metadata:
  name: rag-api
spec:
  hosts:
  - rag-api
  http:
  - route:
    - destination:
        host: rag-api
        subset: stable
      weight: 90
    - destination:
        host: rag-api
        subset: canary
      weight: 10
```

### Rollback Plan

```bash
# Quick rollback
kubectl rollout undo deployment/rag-api

# Or specific revision
kubectl rollout undo deployment/rag-api --to-revision=3

# Verify
kubectl rollout status deployment/rag-api
```

---

## Cost Optimization

### Model Routing

```python
class ModelRouter:
    def select_model(self, query: str, complexity: str) -> str:
        if complexity == "simple":
            return "gpt-3.5-turbo"  # Cheaper
        elif complexity == "complex":
            return "gpt-4o"  # Better reasoning
        elif complexity == "code":
            return "gpt-4o"  # Best for code
        return "gpt-4o-mini"  # Default balance
```

### Caching

```python
import hashlib
import redis

redis_client = redis.Redis()

def cache_key(query: str, params: dict) -> str:
    content = f"{query}:{json.dumps(params, sort_keys=True)}"
    return f"rag:cache:{hashlib.sha256(content.encode()).hexdigest()[:16]}"

async def cached_query(query: str, params: dict) -> Answer:
    key = cache_key(query, params)
    cached = redis_client.get(key)
    if cached:
        return Answer.parse_raw(cached)
    
    answer = await full_pipeline(query, params)
    redis_client.setex(key, 3600, answer.json())  # 1 hour TTL
    return answer
```

---

## Disaster Recovery

### Backup Strategy

| Component | Frequency | Retention | Method |
|-----------|-----------|-----------|--------|
| PostgreSQL | Daily | 30 days | pg_dump + S3 |
| Redis | Hourly | 7 days | RDB + S3 |
| Vector DB | Daily | 14 days | Snapshot + S3 |
| Config/Secrets | On change | Forever | GitOps/Vault |

### RTO/RPO Targets

| Service | RTO | RPO |
|---------|-----|-----|
| API | 15 min | 1 min |
| Database | 30 min | 5 min |
| Vector DB | 1 hour | 1 hour |
| Cache | 5 min | N/A |

---

## Checklist for Production Launch

- [ ] Infrastructure as Code (Terraform/Pulumi)
- [ ] CI/CD pipeline with tests
- [ ] Secrets management configured
- [ ] Monitoring dashboards live
- [ ] Alerting rules configured
- [ ] Log aggregation working
- [ ] Distributed tracing enabled
- [ ] Load testing completed
- [ ] Chaos engineering experiments run
- [ ] Runbook documented
- [ ] On-call rotation defined
- [ ] Backup/restore tested
- [ ] Rollback procedure tested
- [ ] Security scan passed
- [ ] Cost monitoring active
- [ ] Capacity planning done
- [ ] Documentation updated