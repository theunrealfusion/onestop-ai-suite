"""
FastAPI Application for OneStop-AI-Suite

Main entry point with all API endpoints for RAG, Agents, and evaluation.
"""

import time
import uuid
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, Depends, HTTPException, status, BackgroundTasks, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field
from sqlalchemy.ext.asyncio import AsyncSession

from config import get_settings
from database import (
    init_db, close_db, get_db,
    Document, DocumentStatus, Conversation, Message, MessageRole,
    AgentTrajectory, AgentType, EvaluationRun, EvaluationStatus,
    DocumentRepository, ConversationRepository, TrajectoryRepository, EvaluationRepository
)
from rag_service import rag_service, RetrievalResult, GenerationResult


settings = get_settings()

# Security
api_key_header = APIKeyHeader(name=settings.API_KEY_HEADER, auto_error=False)


async def verify_api_key(api_key: str = Depends(api_key_header)) -> str:
    """Verify API key (simplified - in production check against database)"""
    if settings.is_production and not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key required",
        )
    return api_key or "anonymous"


# Lifespan for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    await init_db()
    yield
    # Shutdown
    await close_db()


# Create FastAPI app
app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="OneStop-AI-Suite: Production-ready RAG and Agentic AI API",
    lifespan=lifespan,
    docs_url="/docs" if not settings.is_production else None,
    redoc_url="/redoc" if not settings.is_production else None,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response Models
class HealthResponse(BaseModel):
    status: str
    version: str
    environment: str
    timestamp: str


class DocumentIngestRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=500)
    content: str = Field(..., min_length=1)
    source: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class DocumentIngestResponse(BaseModel):
    id: str
    title: str
    status: str
    chunks_created: int
    message: str


class DocumentListResponse(BaseModel):
    documents: List[Dict[str, Any]]
    total: int
    limit: int
    offset: int


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=5000)
    k: Optional[int] = Field(default=None, ge=1, le=50)
    strategy: str = Field(default="dense", pattern="^(dense|hyde|hybrid|multi_query|parent_child)$")
    system_prompt: Optional[str] = None
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    stream: bool = False


class QueryResponse(BaseModel):
    query: str
    answer: str
    contexts: List[str]
    citations: List[Dict[str, Any]]
    retrieval: Dict[str, Any]
    generation: Dict[str, Any]
    total_latency_ms: float
    timestamp: str


class ConversationCreateRequest(BaseModel):
    user_id: Optional[str] = None
    title: Optional[str] = None
    agent_type: Optional[str] = Field(default=None, pattern="^(rag|react|plan_and_execute|multi_agent)$")
    system_prompt: Optional[str] = None


class ConversationResponse(BaseModel):
    id: str
    user_id: Optional[str]
    title: Optional[str]
    agent_type: Optional[str]
    created_at: str
    updated_at: str


class MessageRequest(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system|tool)$")
    content: str = Field(..., min_length=1)
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


class MessageResponse(BaseModel):
    id: str
    conversation_id: str
    role: str
    content: str
    tool_calls: Optional[List[Dict[str, Any]]]
    tool_call_id: Optional[str]
    metadata: Dict[str, Any]
    created_at: str


class AgentTaskRequest(BaseModel):
    task: str = Field(..., min_length=1, max_length=5000)
    agent_type: str = Field(default="react", pattern="^(react|plan_and_execute|multi_agent)$")
    conversation_id: Optional[str] = None
    config: Optional[Dict[str, Any]] = None


class AgentTaskResponse(BaseModel):
    trajectory_id: str
    task: str
    final_answer: str
    success: bool
    steps: List[Dict[str, Any]]
    total_tokens: Optional[int]
    total_cost: Optional[float]
    duration_ms: Optional[int]


class EvaluationRunRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = None
    eval_type: str = Field(..., pattern="^(ragas|agent|custom)$")
    config: Dict[str, Any] = Field(default_factory=dict)
    test_cases: List[Dict[str, Any]] = Field(default_factory=list)


class EvaluationRunResponse(BaseModel):
    id: str
    name: str
    eval_type: str
    status: str
    metrics: Dict[str, float]
    created_at: str


# --- Health Check ---
@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint"""
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        environment=settings.ENVIRONMENT,
        timestamp=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )


@app.get("/health/ready", tags=["Health"])
async def readiness_check(db: AsyncSession = Depends(get_db)):
    """Readiness check with database connectivity"""
    try:
        from sqlalchemy import text
        await db.execute(text("SELECT 1"))
        return {"status": "ready", "database": "connected"}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"Database not ready: {e}")


# --- Document Endpoints ---
@app.post(
    "/documents", 
    response_model=DocumentIngestResponse, 
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)]
)
async def ingest_document(
    request: DocumentIngestRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Ingest a document for RAG"""
    
    doc = await rag_service.ingest_document(
        session=db,
        title=request.title,
        content=request.content,
        source=request.source,
        metadata=request.metadata,
    )
    
    # Count chunks
    from sqlalchemy import select, func
    chunk_count = await db.scalar(
        select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == doc.id)
    )
    
    return DocumentIngestResponse(
        id=str(doc.id),
        title=doc.title,
        status=doc.status.value,
        chunks_created=chunk_count or 0,
        message="Document ingested successfully",
    )


@app.post(
    "/documents/upload",
    response_model=DocumentIngestResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Documents"],
    dependencies=[Depends(verify_api_key)]
)
async def upload_document(
    file: UploadFile = File(...),
    db: AsyncSession = Depends(get_db),
):
    """Upload and ingest a document file"""
    
    # Validate file
    if file.size > settings.MAX_FILE_SIZE:
        raise HTTPException(400, f"File too large. Max size: {settings.MAX_FILE_SIZE} bytes")
    
    file_ext = "." + file.filename.split(".")[-1].lower()
    if file_ext not in settings.ALLOWED_FILE_TYPES:
        raise HTTPException(400, f"File type not allowed. Allowed: {settings.ALLOWED_FILE_TYPES}")
    
    # Read content
    content = await file.read()
    
    # Extract text based on file type
    if file_ext == ".txt" or file_ext == ".md":
        text = content.decode("utf-8")
    elif file_ext == ".pdf":
        import io
        import pypdf
        pdf = pypdf.PdfReader(io.BytesIO(content))
        text = "\n".join(page.extract_text() for page in pdf.pages)
    elif file_ext == ".docx":
        import io
        from docx import Document as DocxDocument
        doc = DocxDocument(io.BytesIO(content))
        text = "\n".join(p.text for p in doc.paragraphs)
    else:
        text = content.decode("utf-8", errors="ignore")
    
    # Ingest
    doc = await rag_service.ingest_document(
        session=db,
        title=file.filename,
        content=text,
        source="upload",
        file_path=file.filename,
        file_type=file_ext,
    )
    
    from sqlalchemy import select, func
    chunk_count = await db.scalar(
        select(func.count()).select_from(DocumentChunk).where(DocumentChunk.document_id == doc.id)
    )
    
    return DocumentIngestResponse(
        id=str(doc.id),
        title=doc.title,
        status=doc.status.value,
        chunks_created=chunk_count or 0,
        message="Document uploaded and ingested successfully",
    )


@app.get("/documents", response_model=DocumentListResponse, tags=["Documents"])
async def list_documents(
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    """List documents"""
    
    doc_status = DocumentStatus(status) if status else None
    repo = DocumentRepository(db)
    docs = await repo.list(status=doc_status, limit=limit, offset=offset)
    
    return DocumentListResponse(
        documents=[{
            "id": str(d.id),
            "title": d.title,
            "source": d.source,
            "status": d.status.value,
            "file_type": d.file_type,
            "file_size": d.file_size,
            "created_at": d.created_at.isoformat(),
            "processed_at": d.processed_at.isoformat() if d.processed_at else None,
        } for d in docs],
        total=len(docs),
        limit=limit,
        offset=offset,
    )


@app.get("/documents/{document_id}", tags=["Documents"])
async def get_document(
    document_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Get document details"""
    
    repo = DocumentRepository(db)
    doc = await repo.get(uuid.UUID(document_id))
    
    if not doc:
        raise HTTPException(404, "Document not found")
    
    # Get chunks
    from sqlalchemy import select
    chunks_result = await db.execute(
        select(DocumentChunk).where(DocumentChunk.document_id == doc.id).order_by(DocumentChunk.chunk_index)
    )
    chunks = chunks_result.scalars().all()
    
    return {
        "id": str(doc.id),
        "title": doc.title,
        "content": doc.content,
        "source": doc.source,
        "file_path": doc.file_path,
        "file_type": doc.file_type,
        "file_size": doc.file_size,
        "status": doc.status.value,
        "metadata": doc.metadata,
        "chunks": [{
            "id": str(c.id),
            "chunk_index": c.chunk_index,
            "content": c.content,
            "token_count": c.token_count,
            "metadata": c.metadata,
        } for c in chunks],
        "created_at": doc.created_at.isoformat(),
        "updated_at": doc.updated_at.isoformat(),
        "processed_at": doc.processed_at.isoformat() if doc.processed_at else None,
    }


# --- Query Endpoints ---
@app.post("/query", response_model=QueryResponse, tags=["RAG"])
async def query_rag(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(verify_api_key),
):
    """Query the RAG system"""
    
    result = await rag_service.query(
        session=db,
        query=request.query,
        k=request.k,
        strategy=request.strategy,
        system_prompt=request.system_prompt,
        temperature=request.temperature,
    )
    
    return QueryResponse(**result)


@app.post("/query/stream", tags=["RAG"])
async def query_rag_stream(
    request: QueryRequest,
    db: AsyncSession = Depends(get_db),
    api_key: str = Depends(verify_api_key),
):
    """Stream RAG query response"""
    
    # Retrieve first
    retrieval = await rag_service.retrieve(
        query=request.query,
        k=request.k,
        strategy=request.strategy,
    )
    
    # Build context
    contexts = [chunk.content for chunk in retrieval.chunks]
    context_text = "\n\n".join([f"[Source {i+1}] {ctx}" for i, ctx in enumerate(contexts)])
    
    system_prompt = request.system_prompt or """You are a helpful assistant that answers questions using the provided context.
    Cite sources using [Source N] format."""
    
    prompt = f"""Context:
{context_text}

Question: {request.query}

Answer:"""
    
    async def generate_stream():
        from langchain_core.messages import SystemMessage, HumanMessage
        client = rag_service.llm_provider._get_client()
        
        messages = [SystemMessage(content=system_prompt), HumanMessage(content=prompt)]
        
        async for chunk in client.astream(messages):
            if chunk.content:
                yield f"data: {chunk.content}\n\n"
        
        # Send completion with metadata
        yield f"data: [DONE]\n\n"
    
    return StreamingResponse(
        generate_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


# --- Conversation Endpoints ---
@app.post(
    "/conversations",
    response_model=ConversationResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Conversations"],
    dependencies=[Depends(verify_api_key)]
)
async def create_conversation(
    request: ConversationCreateRequest,
    db: AsyncSession = Depends(get_db),
):
    """Create a new conversation"""
    
    agent_type = AgentType(request.agent_type) if request.agent_type else None
    
    conv = Conversation(
        user_id=request.user_id,
        title=request.title,
        agent_type=agent_type,
        system_prompt=request.system_prompt,
    )
    
    repo = ConversationRepository(db)
    conv = await repo.create(conv)
    
    return ConversationResponse(
        id=str(conv.id),
        user_id=conv.user_id,
        title=conv.title,
        agent_type=conv.agent_type.value if conv.agent_type else None,
        created_at=conv.created_at.isoformat(),
        updated_at=conv.updated_at.isoformat(),
    )


@app.get("/conversations", tags=["Conversations"])
async def list_conversations(
    user_id: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    """List conversations"""
    
    repo = ConversationRepository(db)
    convs = await repo.list_by_user(user_id or "anonymous", limit=limit, offset=offset)
    
    return [{
        "id": str(c.id),
        "user_id": c.user_id,
        "title": c.title,
        "agent_type": c.agent_type.value if c.agent_type else None,
        "created_at": c.created_at.isoformat(),
        "updated_at": c.updated_at.isoformat(),
    } for c in convs]


@app.get("/conversations/{conversation_id}", tags=["Conversations"])
async def get_conversation(
    conversation_id: str,
    include_messages: bool = True,
    db: AsyncSession = Depends(get_db),
):
    """Get conversation with messages"""
    
    repo = ConversationRepository(db)
    
    if include_messages:
        conv = await repo.get_with_messages(uuid.UUID(conversation_id))
    else:
        conv = await repo.get(uuid.UUID(conversation_id))
    
    if not conv:
        raise HTTPException(404, "Conversation not found")
    
    result = {
        "id": str(conv.id),
        "user_id": conv.user_id,
        "title": conv.title,
        "agent_type": conv.agent_type.value if conv.agent_type else None,
        "system_prompt": conv.system_prompt,
        "metadata": conv.metadata,
        "created_at": conv.created_at.isoformat(),
        "updated_at": conv.updated_at.isoformat(),
        "ended_at": conv.ended_at.isoformat() if conv.ended_at else None,
    }
    
    if include_messages:
        result["messages"] = [{
            "id": str(m.id),
            "role": m.role.value,
            "content": m.content,
            "tool_calls": m.tool_calls,
            "tool_call_id": m.tool_call_id,
            "metadata": m.metadata,
            "created_at": m.created_at.isoformat(),
        } for m in conv.messages]
    
    return result


@app.post("/conversations/{conversation_id}/messages", tags=["Conversations"])
async def add_message(
    conversation_id: str,
    request: MessageRequest,
    db: AsyncSession = Depends(get_db),
):
    """Add a message to conversation"""
    
    conv = await ConversationRepository(db).get(uuid.UUID(conversation_id))
    if not conv:
        raise HTTPException(404, "Conversation not found")
    
    msg = Message(
        conversation_id=conv.id,
        role=MessageRole(request.role),
        content=request.content,
        tool_calls=request.tool_calls,
        tool_call_id=request.tool_call_id,
        metadata=request.metadata or {},
    )
    
    db.add(msg)
    await db.commit()
    await db.refresh(msg)
    
    return {
        "id": str(msg.id),
        "conversation_id": str(msg.conversation_id),
        "role": msg.role.value,
        "content": msg.content,
        "tool_calls": msg.tool_calls,
        "tool_call_id": msg.tool_call_id,
        "metadata": msg.metadata,
        "created_at": msg.created_at.isoformat(),
    }


# --- Agent Endpoints ---
@app.post("/agents/task", response_model=AgentTaskResponse, tags=["Agents"], dependencies=[Depends(verify_api_key)])
async def run_agent_task(
    request: AgentTaskRequest,
    db: AsyncSession = Depends(get_db),
):
    """Run an agent task"""
    
    # This is a simplified version - in production, use the full agent system
    from tutorials.agentic_rag.agentic_rag import AgenticRAG, AgenticRAGConfig, LLMProvider
    from langchain_core.documents import Document
    
    config = AgenticRAGConfig(
        llm_provider=LLMProvider(settings.DEFAULT_LLM_PROVIDER),
        chat_model=settings.DEFAULT_CHAT_MODEL,
    )
    
    # Load demo documents
    from tutorials.agentic_rag.agentic_rag import load_demo_documents
    documents = load_demo_documents()
    
    rag = AgenticRAG(config, documents)
    
    start_time = time.time()
    answer = rag.invoke(request.task)
    duration_ms = (time.time() - start_time) * 1000
    
    # Save trajectory
    trajectory = AgentTrajectory(
        conversation_id=uuid.UUID(request.conversation_id) if request.conversation_id else None,
        task=request.task,
        agent_type=AgentType(request.agent_type),
        steps=[],  # Simplified
        final_answer=answer,
        success=True,
        duration_ms=int(duration_ms),
    )
    
    repo = TrajectoryRepository(db)
    trajectory = await repo.create(trajectory)
    
    return AgentTaskResponse(
        trajectory_id=str(trajectory.id),
        task=request.task,
        final_answer=answer,
        success=True,
        steps=[],
        total_tokens=None,
        total_cost=None,
        duration_ms=int(duration_ms),
    )


# --- Evaluation Endpoints ---
@app.post(
    "/evaluations",
    response_model=EvaluationRunResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["Evaluation"],
    dependencies=[Depends(verify_api_key)]
)
async def create_evaluation(
    request: EvaluationRunRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
):
    """Create and run an evaluation"""
    
    eval_run = EvaluationRun(
        name=request.name,
        description=request.description,
        eval_type=request.eval_type,
        status=EvaluationStatus.RUNNING,
        config=request.config,
        dataset_size=len(request.test_cases),
    )
    
    repo = EvaluationRepository(db)
    eval_run = await repo.create(eval_run)
    
    # Run evaluation in background
    background_tasks.add_task(run_evaluation_background, eval_run.id, request)
    
    return EvaluationRunResponse(
        id=str(eval_run.id),
        name=eval_run.name,
        eval_type=eval_run.eval_type,
        status=eval_run.status.value,
        metrics={},
        created_at=eval_run.created_at.isoformat(),
    )


async def run_evaluation_background(eval_id: str, request: EvaluationRunRequest):
    """Background task for running evaluation"""
    # This would run the actual evaluation
    # Simplified for demo
    pass


@app.get("/evaluations", tags=["Evaluation"])
async def list_evaluations(
    eval_type: Optional[str] = None,
    status: Optional[str] = None,
    limit: int = 50,
    offset: int = 0,
    db: AsyncSession = Depends(get_db),
):
    """List evaluation runs"""
    
    repo = EvaluationRepository(db)
    eval_status = EvaluationStatus(status) if status else None
    evals = await repo.list(eval_type=eval_type, status=eval_status, limit=limit, offset=offset)
    
    return [{
        "id": str(e.id),
        "name": e.name,
        "eval_type": e.eval_type,
        "status": e.status.value,
        "metrics": e.metrics,
        "dataset_size": e.dataset_size,
        "created_at": e.created_at.isoformat(),
        "completed_at": e.completed_at.isoformat() if e.completed_at else None,
    } for e in evals]


@app.get("/evaluations/{evaluation_id}", tags=["Evaluation"])
async def get_evaluation(
    evaluation_id: str,
    db: AsyncSession = Depends(get_db),
):
    """Get evaluation results"""
    
    repo = EvaluationRepository(db)
    eval_run = await repo.get(uuid.UUID(evaluation_id))
    
    if not eval_run:
        raise HTTPException(404, "Evaluation not found")
    
    return {
        "id": str(eval_run.id),
        "name": eval_run.name,
        "description": eval_run.description,
        "eval_type": eval_run.eval_type,
        "status": eval_run.status.value,
        "config": eval_run.config,
        "metrics": eval_run.metrics,
        "per_sample_results": eval_run.per_sample_results,
        "dataset_size": eval_run.dataset_size,
        "error_message": eval_run.error_message,
        "created_at": eval_run.created_at.isoformat(),
        "started_at": eval_run.started_at.isoformat() if eval_run.started_at else None,
        "completed_at": eval_run.completed_at.isoformat() if eval_run.completed_at else None,
    }


# --- Metrics Endpoint ---
@app.get("/metrics", tags=["Monitoring"])
async def prometheus_metrics():
    """Prometheus metrics endpoint"""
    from prometheus_client import generate_latest, CONTENT_TYPE_LATEST
    from fastapi.responses import Response
    
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        workers=settings.WORKERS,
        reload=settings.DEBUG,
    )