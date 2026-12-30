# Tutorial 8: Production Deployment

Welcome to the Production Deployment tutorial! This module covers deploying RAG and agentic AI systems to production with FastAPI, Docker, monitoring, and best practices.

## Overview

In this tutorial, you'll learn:
- **FastAPI Application** - REST API for RAG/Agent endpoints
- **Docker Containerization** - Multi-stage builds, optimization
- **Configuration Management** - Environment-based config, secrets
- **Database Integration** - PostgreSQL for persistence, Redis for caching
- **Monitoring & Logging** - Structured logging, metrics, health checks
- **CI/CD Pipeline** - GitHub Actions for testing and deployment
- **Scaling & Performance** - Load balancing, async, connection pooling
- **Security** - Authentication, rate limiting, input validation

## Prerequisites

- Python 3.10+
- Completed Tutorials 1-7
- Docker & Docker Compose installed
- Install required packages:

```sh
pip install fastapi uvicorn pydantic pydantic-settings python-dotenv sqlalchemy asyncpg redis prometheus-client structlog python-multipart
```

## Files

- `main.py` - FastAPI application
- `config.py` - Configuration management
- `database.py` - Database models and connection
- `rag_service.py` - RAG service implementation
- `agent_service.py` - Agent service implementation
- `docker/Dockerfile` - Multi-stage Docker build
- `docker/docker-compose.yml` - Local development stack
- `docker/docker-compose.prod.yml` - Production stack
- `github/workflows/ci.yml` - CI/CD pipeline
- `prometheus/prometheus.yml` - Prometheus config
- `grafana/dashboards/` - Grafana dashboards
- `README.md` - This file

## Key Concepts (with References)

### 1. FastAPI for ML/AI Services
**Reference**: FastAPI Docs - https://fastapi.tiangolo.com/

FastAPI advantages for AI:
- **Async support** - Critical for LLM API calls
- **Automatic OpenAPI docs** - `/docs` and `/redoc`
- **Pydantic validation** - Request/response validation
- **Dependency injection** - Clean service layer
- **Background tasks** - Async processing
- **WebSocket support** - Streaming responses

### 2. Configuration Management
**Reference**: Pydantic Settings - https://docs.pydantic.dev/latest/concepts/pydantic_settings/

Best practices:
- Environment-specific configs (dev/staging/prod)
- Secrets from environment variables or secret managers
- Type-safe configuration with validation
- `.env` for local, secret manager for production

### 3. Database Design for RAG/Agents

**PostgreSQL Tables**:
- `documents` - Source documents with metadata
- `chunks` - Document chunks with embeddings (or vector column)
- `conversations` - Chat sessions
- `messages` - Individual messages
- `trajectories` - Agent execution traces
- `evaluations` - Evaluation results
- `api_keys` - User API keys for multi-tenancy

**Redis Usage**:
- Caching embeddings
- Rate limiting
- Session storage
- Task queues (Celery/RQ)

### 4. Docker Best Practices

**Multi-stage Build**:
```dockerfile
# Build stage
FROM python:3.11-slim as builder
# Install build deps, compile wheels

# Runtime stage
FROM python:3.11-slim
# Copy only runtime deps
```

**Optimization**:
- Use `.dockerignore`
- Leverage layer caching
- Non-root user
- Health checks
- Resource limits

### 5. Monitoring Stack

**Prometheus Metrics**:
- Request latency (histogram)
- Request count (counter)
- Error rate (counter)
- Active connections (gauge)
- Token usage (counter/histogram)
- Cost tracking (counter)

**Grafana Dashboards**:
- Request volume & latency
- Error rates & types
- Token usage & costs
- RAG quality metrics
- Agent success rates

**Structured Logging**:
- JSON format for parsing
- Correlation IDs for tracing
- Log levels: DEBUG, INFO, WARNING, ERROR
- Structlog for structured logging

### 6. Security

**Authentication**:
- API Keys (simple)
- JWT/OAuth2 (advanced)
- API Key per user/tenant

**Rate Limiting**:
- Per-user limits
- Burst protection
- Redis-backed sliding window

**Input Validation**:
- Pydantic models
- Sanitization
- Size limits

### 7. CI/CD Pipeline

**GitHub Actions Stages**:
1. **Lint & Type Check** - Ruff, MyPy
2. **Unit Tests** - Pytest with coverage
3. **Integration Tests** - Testcontainers
4. **Security Scan** - Trivy, Bandit
5. **Build & Push** - Multi-arch Docker
6. **Deploy** - Kubernetes/ECS/Cloud Run

## Architecture Diagram

```
┌─────────────┐     ┌─────────────┐     ┌─────────────┐
│   Client    │────▶│  Load Bal.  │────▶│  FastAPI    │
└─────────────┘     └─────────────┘     │  (xN pods)  │
                                        └──────┬──────┘
                                               │
                    ┌──────────────────────────┼──────────────────────────┐
                    ▼                          ▼                          ▼
           ┌───────────────┐          ┌───────────────┐          ┌───────────────┐
           │  PostgreSQL   │          │     Redis     │          │  Vector DB    │
           │  (Metadata,   │          │  (Cache,      │          │  (Chroma/     │
           │   Traces)     │          │   Rate Limit, │          │   Pinecone/   │
           │               │          │   Sessions)   │          │   Qdrant)     │
           └───────────────┘          └───────────────┘          └───────────────┘
                    │                          │                          │
                    └──────────────────────────┼──────────────────────────┘
                                               ▼
                                        ┌───────────────┐
                                        │  Monitoring   │
                                        │  (Prometheus, │
                                        │   Grafana,    │
                                        │   LangSmith)  │
                                        └───────────────┘
```

## How to Run

### Local Development
```bash
# Start all services
docker-compose -f docker/docker-compose.yml up -d

# View logs
docker-compose -f docker/docker-compose.yml logs -f api

# Run tests
pytest tests/
```

### Production Deployment
```bash
# Build production image
docker build -f docker/Dockerfile -t onestop-ai-suite:latest .

# Deploy with production compose
docker-compose -f docker/docker-compose.prod.yml up -d
```

## Next Steps

- Set up Kubernetes manifests for scaling
- Implement feature flags
- Add distributed tracing (Jaeger/Zipkin)
- Set up automated rollbacks
- Implement chaos engineering

---

## References & Further Reading

### FastAPI & Deployment
- **FastAPI Docs**: https://fastapi.tiangolo.com/
- **FastAPI Production**: https://fastapi.tiangolo.com/deployment/
- **Docker Python Guide**: https://docs.docker.com/language/python/

### Monitoring
- **Prometheus**: https://prometheus.io/docs/
- **Grafana**: https://grafana.com/docs/
- **Structlog**: https://www.structlog.org/

### Security
- **OWASP API Security**: https://owasp.org/www-project-api-security/
- **FastAPI Security**: https://fastapi.tiangolo.com/tutorial/security/

### CI/CD
- **GitHub Actions**: https://docs.github.com/en/actions
- **Docker Build**: https://docs.docker.com/build/

### Expert Resources
- **Andrej Karpathy's "Zero to Hero"**: https://github.com/karpathy/nn-zero-to-hero
- **Karpathy's "State of GPT"**: https://www.youtube.com/watch?v=bZQun8Y4L2A
- **LangChain Production**: https://python.langchain.com/docs/guides/production/