"""
Database Models and Connection Management

Uses SQLAlchemy 2.0 with async support for PostgreSQL.
Includes models for documents, conversations, agents, and evaluations.
"""

import uuid
from datetime import datetime
from typing import Optional, List, Dict, Any
from enum import Enum as PyEnum

from sqlalchemy import (
    String, Text, DateTime, ForeignKey, Index, JSON, Integer, Float, Boolean, Enum as SQLEnum
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.ext.asyncio import (
    AsyncSession, async_sessionmaker, create_async_engine, AsyncEngine
)

from config import get_settings


settings = get_settings()


class Base(DeclarativeBase):
    """Base class for all models"""
    pass


class DocumentStatus(PyEnum):
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class MessageRole(PyEnum):
    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"
    TOOL = "tool"


class AgentType(PyEnum):
    RAG = "rag"
    REACT = "react"
    PLAN_AND_EXECUTE = "plan_and_execute"
    MULTI_AGENT = "multi_agent"


class EvaluationStatus(PyEnum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class Document(Base):
    """Source documents for RAG"""
    __tablename__ = "documents"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    file_path: Mapped[Optional[str]] = mapped_column(String(1000), nullable=True)
    file_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    file_size: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    status: Mapped[DocumentStatus] = mapped_column(
        SQLEnum(DocumentStatus), default=DocumentStatus.PENDING, nullable=False
    )
    metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    processed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    # Relationships
    chunks: Mapped[List["DocumentChunk"]] = relationship(back_populates="document", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("ix_documents_status", "status"),
        Index("ix_documents_source", "source"),
        Index("ix_documents_created_at", "created_at"),
    )


class DocumentChunk(Base):
    """Document chunks with embeddings"""
    __tablename__ = "document_chunks"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    document_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("documents.id", ondelete="CASCADE"), nullable=False
    )
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    token_count: Mapped[int] = mapped_column(Integer, nullable=False)
    embedding: Mapped[Optional[List[float]]] = mapped_column(JSONB, nullable=True)  # Store as JSON array
    embedding_model: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    # Relationships
    document: Mapped["Document"] = relationship(back_populates="chunks")
    
    __table_args__ = (
        Index("ix_chunks_document_id", "document_id"),
        Index("ix_chunks_chunk_index", "document_id", "chunk_index"),
    )


class Conversation(Base):
    """Chat conversations"""
    __tablename__ = "conversations"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    agent_type: Mapped[Optional[AgentType]] = mapped_column(SQLEnum(AgentType), nullable=True)
    system_prompt: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    ended_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    # Relationships
    messages: Mapped[List["Message"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")
    trajectories: Mapped[List["AgentTrajectory"]] = relationship(back_populates="conversation", cascade="all, delete-orphan")
    
    __table_args__ = (
        Index("ix_conversations_user_id", "user_id"),
        Index("ix_conversations_created_at", "created_at"),
    )


class Message(Base):
    """Individual messages in conversations"""
    __tablename__ = "messages"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    role: Mapped[MessageRole] = mapped_column(SQLEnum(MessageRole), nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tool_calls: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSONB, nullable=True)
    tool_call_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    token_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    # Relationships
    conversation: Mapped["Conversation"] = relationship(back_populates="messages")
    
    __table_args__ = (
        Index("ix_messages_conversation_id", "conversation_id"),
        Index("ix_messages_created_at", "created_at"),
    )


class AgentTrajectory(Base):
    """Agent execution trajectories for evaluation"""
    __tablename__ = "agent_trajectories"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    conversation_id: Mapped[Optional[uuid.UUID]] = mapped_column(
        UUID(as_uuid=True), ForeignKey("conversations.id", ondelete="SET NULL"), nullable=True
    )
    task: Mapped[str] = mapped_column(Text, nullable=False)
    agent_type: Mapped[AgentType] = mapped_column(SQLEnum(AgentType), nullable=False)
    steps: Mapped[List[Dict[str, Any]]] = mapped_column(JSONB, default=list)
    final_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    success: Mapped[bool] = mapped_column(Boolean, default=False)
    ground_truth: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    evaluation_scores: Mapped[Dict[str, float]] = mapped_column(JSONB, default=dict)
    total_tokens: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    total_cost: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    duration_ms: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    metadata: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    # Relationships
    conversation: Mapped[Optional["Conversation"]] = relationship(back_populates="trajectories")
    
    __table_args__ = (
        Index("ix_trajectories_conversation_id", "conversation_id"),
        Index("ix_trajectories_agent_type", "agent_type"),
        Index("ix_trajectories_success", "success"),
        Index("ix_trajectories_created_at", "created_at"),
    )


class EvaluationRun(Base):
    """Evaluation runs for RAG/Agent systems"""
    __tablename__ = "evaluation_runs"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    eval_type: Mapped[str] = mapped_column(String(50), nullable=False)  # ragas, agent, custom
    status: Mapped[EvaluationStatus] = mapped_column(
        SQLEnum(EvaluationStatus), default=EvaluationStatus.PENDING, nullable=False
    )
    config: Mapped[Dict[str, Any]] = mapped_column(JSONB, default=dict)
    metrics: Mapped[Dict[str, float]] = mapped_column(JSONB, default=dict)
    per_sample_results: Mapped[List[Dict[str, Any]]] = mapped_column(JSONB, default=list)
    dataset_size: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    
    __table_args__ = (
        Index("ix_eval_runs_status", "status"),
        Index("ix_eval_runs_eval_type", "eval_type"),
        Index("ix_eval_runs_created_at", "created_at"),
    )


class APIKey(Base):
    """API Keys for authentication"""
    __tablename__ = "api_keys"
    
    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    key_hash: Mapped[str] = mapped_column(String(255), nullable=False, unique=True, index=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True, index=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    rate_limit: Mapped[int] = mapped_column(Integer, default=100)
    rate_limit_window: Mapped[int] = mapped_column(Integer, default=60)
    expires_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    last_used_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    
    __table_args__ = (
        Index("ix_api_keys_user_id", "user_id"),
        Index("ix_api_keys_active", "is_active"),
    )


# --- Database Connection ---

engine: Optional[AsyncEngine] = None
async_session_factory: Optional[async_sessionmaker[AsyncSession]] = None


async def init_db() -> None:
    """Initialize database connection and create tables"""
    global engine, async_session_factory
    
    engine = create_async_engine(
        settings.DATABASE_URL,
        pool_size=settings.DATABASE_POOL_SIZE,
        max_overflow=settings.DATABASE_MAX_OVERFLOW,
        pool_timeout=settings.DATABASE_POOL_TIMEOUT,
        echo=settings.DEBUG,
        pool_pre_ping=True,
    )
    
    async_session_factory = async_sessionmaker(
        engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    
    # Create tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)


async def close_db() -> None:
    """Close database connections"""
    global engine
    if engine:
        await engine.dispose()


async def get_db() -> AsyncSession:
    """Dependency for FastAPI to get DB session"""
    if not async_session_factory:
        await init_db()
    
    async with async_session_factory() as session:
        try:
            yield session
            await session.commit()
        except Exception:
            await session.rollback()
            raise
        finally:
            await session.close()


# --- Repository Classes ---

class DocumentRepository:
    """Repository for document operations"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, document: Document) -> Document:
        self.session.add(document)
        await self.session.flush()
        return document
    
    async def get(self, document_id: uuid.UUID) -> Optional[Document]:
        return await self.session.get(Document, document_id)
    
    async def list(
        self, 
        status: Optional[DocumentStatus] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[Document]:
        from sqlalchemy import select
        query = select(Document)
        if status:
            query = query.where(Document.status == status)
        query = query.order_by(Document.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def update_status(self, document_id: uuid.UUID, status: DocumentStatus) -> bool:
        from sqlalchemy import update
        result = await self.session.execute(
            update(Document)
            .where(Document.id == document_id)
            .values(status=status, updated_at=datetime.utcnow())
        )
        return result.rowcount > 0


class ConversationRepository:
    """Repository for conversation operations"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, conversation: Conversation) -> Conversation:
        self.session.add(conversation)
        await self.session.flush()
        return conversation
    
    async def get(self, conversation_id: uuid.UUID) -> Optional[Conversation]:
        return await self.session.get(Conversation, conversation_id)
    
    async def get_with_messages(self, conversation_id: uuid.UUID) -> Optional[Conversation]:
        from sqlalchemy import select
        from sqlalchemy.orm import selectinload
        query = select(Conversation).options(
            selectinload(Conversation.messages)
        ).where(Conversation.id == conversation_id)
        result = await self.session.execute(query)
        return result.scalar_one_or_none()
    
    async def list_by_user(
        self, 
        user_id: str,
        limit: int = 50,
        offset: int = 0
    ) -> List[Conversation]:
        from sqlalchemy import select
        query = select(Conversation).where(
            Conversation.user_id == user_id
        ).order_by(Conversation.updated_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(query)
        return list(result.scalars().all())


class TrajectoryRepository:
    """Repository for agent trajectory operations"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, trajectory: AgentTrajectory) -> AgentTrajectory:
        self.session.add(trajectory)
        await self.session.flush()
        return trajectory
    
    async def get(self, trajectory_id: uuid.UUID) -> Optional[AgentTrajectory]:
        return await self.session.get(AgentTrajectory, trajectory_id)
    
    async def list_by_conversation(self, conversation_id: uuid.UUID) -> List[AgentTrajectory]:
        from sqlalchemy import select
        query = select(AgentTrajectory).where(
            AgentTrajectory.conversation_id == conversation_id
        ).order_by(AgentTrajectory.created_at.desc())
        result = await self.session.execute(query)
        return list(result.scalars().all())
    
    async def get_success_rate(self, agent_type: Optional[AgentType] = None) -> float:
        from sqlalchemy import select, func
        query = select(func.avg(AgentTrajectory.success.cast(Integer)))
        if agent_type:
            query = query.where(AgentTrajectory.agent_type == agent_type)
        result = await self.session.execute(query)
        return result.scalar() or 0.0


class EvaluationRepository:
    """Repository for evaluation runs"""
    
    def __init__(self, session: AsyncSession):
        self.session = session
    
    async def create(self, evaluation: EvaluationRun) -> EvaluationRun:
        self.session.add(evaluation)
        await self.session.flush()
        return evaluation
    
    async def get(self, evaluation_id: uuid.UUID) -> Optional[EvaluationRun]:
        return await self.session.get(EvaluationRun, evaluation_id)
    
    async def list(
        self,
        eval_type: Optional[str] = None,
        status: Optional[EvaluationStatus] = None,
        limit: int = 50,
        offset: int = 0
    ) -> List[EvaluationRun]:
        from sqlalchemy import select
        query = select(EvaluationRun)
        if eval_type:
            query = query.where(EvaluationRun.eval_type == eval_type)
        if status:
            query = query.where(EvaluationRun.status == status)
        query = query.order_by(EvaluationRun.created_at.desc()).limit(limit).offset(offset)
        result = await self.session.execute(query)
        return list(result.scalars().all())