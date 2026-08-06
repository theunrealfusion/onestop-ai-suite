"""
RAG Service Implementation

Provides high-level RAG operations: document ingestion, retrieval, generation.
Integrates with vector databases and LLM providers.
"""

import os
import uuid
import time
import hashlib
from typing import List, Dict, Any, Optional, AsyncGenerator
from dataclasses import dataclass
from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from database import (
    Document, DocumentChunk, DocumentStatus, DocumentRepository
)
from config import get_settings


settings = get_settings()


@dataclass
class RetrievalResult:
    """Result from retrieval"""
    chunks: List[DocumentChunk]
    scores: List[float]
    query: str
    strategy: str
    latency_ms: float


@dataclass
class GenerationResult:
    """Result from generation"""
    answer: str
    contexts: List[str]
    citations: List[Dict[str, Any]]
    tokens_used: Dict[str, int]
    latency_ms: float
    model: str


class EmbeddingProvider:
    """Embedding generation with multiple provider support"""
    
    def __init__(self):
        self.provider = settings.DEFAULT_LLM_PROVIDER
        self.model = settings.DEFAULT_EMBEDDING_MODEL
        self._client = None
    
    def _get_client(self):
        if self._client is None:
            if self.provider == "openai":
                from langchain_openai import OpenAIEmbeddings
                self._client = OpenAIEmbeddings(
                    model=self.model or "text-embedding-3-small",
                    api_key=settings.OPENAI_API_KEY,
                )
            elif self.provider == "gemini":
                from langchain_google_genai import GoogleGenerativeAIEmbeddings
                self._client = GoogleGenerativeAIEmbeddings(
                    model=self.model or "models/gemini-embedding-001",
                    google_api_key=settings.GOOGLE_API_KEY,
                )
            else:
                from langchain_community.embeddings import HuggingFaceEmbeddings
                self._client = HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2",
                )
        return self._client
    
    async def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple texts"""
        client = self._get_client()
        # Run in thread pool for async
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, client.embed_documents, texts)
    
    async def embed_query(self, query: str) -> List[float]:
        """Embed a single query"""
        client = self._get_client()
        import asyncio
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, client.embed_query, query)


class VectorStore:
    """Vector store abstraction"""
    
    def __init__(self):
        self.store_type = settings.VECTOR_DB_TYPE
        self._client = None
        self._collection = None
    
    def _get_client(self):
        if self._client is None:
            if self.store_type == "chromadb":
                import chromadb
                from chromadb.utils import embedding_functions
                
                if settings.CHROMA_HOST and settings.CHROMA_PORT:
                    self._client = chromadb.HttpClient(
                        host=settings.CHROMA_HOST,
                        port=settings.CHROMA_PORT,
                    )
                else:
                    self._client = chromadb.PersistentClient(
                        path=settings.CHROMA_PERSIST_DIR,
                    )
            elif self.store_type == "pinecone":
                import pinecone
                pinecone.init(
                    api_key=settings.PINECONE_API_KEY,
                    environment=settings.PINECONE_ENVIRONMENT,
                )
                self._client = pinecone.Index(settings.PINECONE_INDEX)
            elif self.store_type == "qdrant":
                from qdrant_client import QdrantClient
                self._client = QdrantClient(
                    url=settings.QDRANT_URL,
                    api_key=settings.QDRANT_API_KEY or None,
                )
        return self._client
    
    async def add_documents(
        self, 
        documents: List[str], 
        embeddings: List[List[float]], 
        metadatas: List[Dict[str, Any]], 
        ids: List[str]
    ) -> None:
        """Add documents to vector store"""
        client = self._get_client()
        import asyncio
        loop = asyncio.get_event_loop()
        
        if self.store_type == "chromadb":
            collection = client.get_or_create_collection("documents")
            await loop.run_in_executor(
                None, 
                collection.add,
                documents, embeddings, metadatas, ids
            )
        elif self.store_type == "pinecone":
            vectors = [
                {"id": id_, "values": emb, "metadata": meta}
                for id_, emb, meta in zip(ids, embeddings, metadatas)
            ]
            await loop.run_in_executor(None, client.upsert, vectors)
        elif self.store_type == "qdrant":
            from qdrant_client.models import PointStruct
            points = [
                PointStruct(id=id_, vector=emb, payload={**meta, "text": doc})
                for id_, emb, meta, doc in zip(ids, embeddings, metadatas, documents)
            ]
            await loop.run_in_executor(None, client.upsert, "documents", points)
    
    async def similarity_search(
        self, 
        query_embedding: List[float], 
        k: int = 10,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Dict[str, Any]]:
        """Search for similar documents"""
        client = self._get_client()
        import asyncio
        loop = asyncio.get_event_loop()
        
        if self.store_type == "chromadb":
            collection = client.get_collection("documents")
            results = await loop.run_in_executor(
                None,
                collection.query,
                [query_embedding], k, None, filter_metadata, ["documents", "metadatas", "distances"]
            )
            return [
                {
                    "content": doc,
                    "metadata": meta,
                    "score": 1 - dist,  # Convert distance to similarity
                }
                for doc, meta, dist in zip(
                    results["documents"][0],
                    results["metadatas"][0],
                    results["distances"][0],
                )
            ]
        elif self.store_type == "pinecone":
            results = await loop.run_in_executor(
                None,
                client.query,
                query_embedding, k, filter_metadata, True, True
            )
            return [
                {
                    "content": match.metadata.get("text", ""),
                    "metadata": match.metadata,
                    "score": match.score,
                }
                for match in results.matches
            ]
        elif self.store_type == "qdrant":
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            filter_ = None
            if filter_metadata:
                filter_ = Filter(
                    must=[
                        FieldCondition(key=k, match=MatchValue(value=v))
                        for k, v in filter_metadata.items()
                    ]
                )
            results = await loop.run_in_executor(
                None,
                client.search,
                "documents", query_embedding, k, filter_
            )
            return [
                {
                    "content": hit.payload.get("text", ""),
                    "metadata": {k: v for k, v in hit.payload.items() if k != "text"},
                    "score": hit.score,
                }
                for hit in results
            ]
        return []


class DocumentProcessor:
    """Process documents into chunks"""
    
    def __init__(self):
        self.chunk_size = settings.CHUNK_SIZE
        self.chunk_overlap = settings.CHUNK_OVERLAP
    
    def chunk_text(self, text: str, metadata: Dict[str, Any] = None) -> List[Dict[str, Any]]:
        """Split text into overlapping chunks"""
        from langchain_text_splitters import RecursiveCharacterTextSplitter
        
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", " ", ""],
        )
        
        chunks = splitter.split_text(text)
        
        result = []
        for i, chunk in enumerate(chunks):
            chunk_meta = metadata or {}
            chunk_meta.update({
                "chunk_index": i,
                "total_chunks": len(chunks),
            })
            result.append({
                "content": chunk,
                "metadata": chunk_meta,
                "token_count": len(chunk) // 4,  # Rough estimate
            })
        
        return result


class LLMProvider:
    """LLM generation with multiple provider support"""
    
    def __init__(self):
        self.provider = settings.DEFAULT_LLM_PROVIDER
        self.model = settings.DEFAULT_CHAT_MODEL
        self.temperature = settings.DEFAULT_TEMPERATURE
        self.max_tokens = settings.DEFAULT_MAX_TOKENS
        self._client = None
    
    def _get_client(self):
        if self._client is None:
            if self.provider == "openai":
                from langchain_openai import ChatOpenAI
                self._client = ChatOpenAI(
                    model=self.model or "gpt-4o-mini",
                    api_key=settings.OPENAI_API_KEY,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            elif self.provider == "anthropic":
                from langchain_anthropic import ChatAnthropic
                self._client = ChatAnthropic(
                    model=self.model or "claude-3-haiku-20240307",
                    api_key=settings.ANTHROPIC_API_KEY,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            elif self.provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._client = ChatGoogleGenerativeAI(
                    model=self.model or "gemini-2.0-flash-exp",
                    google_api_key=settings.GOOGLE_API_KEY,
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                )
            else:
                raise ValueError(f"Unsupported provider: {self.provider}")
        return self._client
    
    async def generate(
        self, 
        prompt: str, 
        system_prompt: str = None,
        temperature: float = None,
        max_tokens: int = None,
        stream: bool = False
    ) -> GenerationResult:
        """Generate response"""
        client = self._get_client()
        import asyncio
        loop = asyncio.get_event_loop()
        
        start_time = time.time()
        
        messages = []
        if system_prompt:
            from langchain_core.messages import SystemMessage
            messages.append(SystemMessage(content=system_prompt))
        from langchain_core.messages import HumanMessage
        messages.append(HumanMessage(content=prompt))
        
        if stream:
            # Return async generator
            return self._generate_stream(messages, temperature, max_tokens)
        
        response = await loop.run_in_executor(
            None,
            client.invoke,
            messages,
        )
        
        latency_ms = (time.time() - start_time) * 1000
        
        # Extract token usage (approximate)
        tokens_used = {
            "input": len(prompt) // 4 + (len(system_prompt) // 4 if system_prompt else 0),
            "output": len(response.content) // 4,
        }
        
        return GenerationResult(
            answer=response.content,
            contexts=[],  # Will be filled by caller
            citations=[],
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            model=self.model,
        )
    
    async def _generate_stream(
        self, 
        messages: List, 
        temperature: float = None,
        max_tokens: int = None
    ) -> AsyncGenerator[str, None]:
        """Stream response"""
        client = self._get_client()
        async for chunk in client.astream(messages):
            if chunk.content:
                yield chunk.content


class RAGService:
    """Main RAG service orchestrating all components"""
    
    def __init__(self):
        self.embedding_provider = EmbeddingProvider()
        self.vector_store = VectorStore()
        self.document_processor = DocumentProcessor()
        self.llm_provider = LLMProvider()
        self.doc_repo = None
    
    def _get_doc_repo(self, session: AsyncSession) -> DocumentRepository:
        if self.doc_repo is None:
            self.doc_repo = DocumentRepository(session)
        return self.doc_repo
    
    async def ingest_document(
        self,
        session: AsyncSession,
        title: str,
        content: str,
        source: str = None,
        file_path: str = None,
        file_type: str = None,
        metadata: Dict[str, Any] = None,
    ) -> Document:
        """Ingest a document into the system"""
        
        # Create document record
        doc = Document(
            title=title,
            content=content,
            source=source,
            file_path=file_path,
            file_type=file_type,
            file_size=len(content.encode()),
            status=DocumentStatus.PROCESSING,
            metadata=metadata or {},
        )
        
        repo = self._get_doc_repo(session)
        doc = await repo.create(doc)
        
        try:
            # Process into chunks
            chunks_data = self.document_processor.chunk_text(content, metadata)
            
            # Generate embeddings
            chunk_texts = [c["content"] for c in chunks_data]
            embeddings = await self.embedding_provider.embed_texts(chunk_texts)
            
            # Create chunk records
            chunk_records = []
            vector_ids = []
            vector_metadatas = []
            
            for i, (chunk_data, embedding) in enumerate(zip(chunks_data, embeddings)):
                chunk_id = uuid.uuid4()
                vector_id = str(chunk_id)
                
                chunk = DocumentChunk(
                    id=chunk_id,
                    document_id=doc.id,
                    chunk_index=i,
                    content=chunk_data["content"],
                    token_count=chunk_data["token_count"],
                    embedding=embedding,
                    embedding_model=settings.DEFAULT_EMBEDDING_MODEL,
                    metadata=chunk_data["metadata"],
                )
                chunk_records.append(chunk)
                vector_ids.append(vector_id)
                vector_metadatas.append({
                    "document_id": str(doc.id),
                    "chunk_index": i,
                    **chunk_data["metadata"],
                })
            
            # Bulk insert chunks
            session.add_all(chunk_records)
            await session.flush()
            
            # Add to vector store
            await self.vector_store.add_documents(
                documents=chunk_texts,
                embeddings=embeddings,
                metadatas=vector_metadatas,
                ids=vector_ids,
            )
            
            # Update document status
            await repo.update_status(doc.id, DocumentStatus.COMPLETED)
            
            return doc
            
        except Exception as e:
            await repo.update_status(doc.id, DocumentStatus.FAILED)
            raise
    
    async def retrieve(
        self,
        query: str,
        k: int = None,
        strategy: str = "dense",
        filter_metadata: Dict[str, Any] = None,
    ) -> RetrievalResult:
        """Retrieve relevant chunks for a query"""
        
        start_time = time.time()
        k = k or settings.TOP_K_RETRIEVAL
        
        # Generate query embedding
        query_embedding = await self.embedding_provider.embed_query(query)
        
        # Search vector store
        results = await self.vector_store.similarity_search(
            query_embedding=query_embedding,
            k=k,
            filter_metadata=filter_metadata,
        )
        
        # Convert to DocumentChunk objects
        chunks = []
        scores = []
        for result in results:
            # Create mock chunk (in production, fetch from DB)
            chunk = DocumentChunk(
                id=uuid.uuid4(),
                document_id=uuid.UUID(result["metadata"].get("document_id", str(uuid.uuid4()))),
                chunk_index=result["metadata"].get("chunk_index", 0),
                content=result["content"],
                token_count=len(result["content"]) // 4,
                metadata=result["metadata"],
            )
            chunks.append(chunk)
            scores.append(result["score"])
        
        latency_ms = (time.time() - start_time) * 1000
        
        return RetrievalResult(
            chunks=chunks,
            scores=scores,
            query=query,
            strategy=strategy,
            latency_ms=latency_ms,
        )
    
    async def generate(
        self,
        query: str,
        retrieval_result: RetrievalResult,
        system_prompt: str = None,
        temperature: float = None,
    ) -> GenerationResult:
        """Generate answer from retrieved context"""
        
        # Build context from retrieved chunks
        contexts = [chunk.content for chunk in retrieval_result.chunks]
        context_text = "\n\n".join([
            f"[Source {i+1}] {ctx}" 
            for i, ctx in enumerate(contexts)
        ])
        
        # Default RAG prompt
        if system_prompt is None:
            system_prompt = """You are a helpful assistant that answers questions using the provided context.
            Cite sources using [Source N] format.
            If the context doesn't contain enough information, say so and use your general knowledge.
            Be accurate and concise."""
        
        prompt = f"""Context:
{context_text}

Question: {query}

Answer:"""
        
        # Generate
        result = await self.llm_provider.generate(
            prompt=prompt,
            system_prompt=system_prompt,
            temperature=temperature or settings.DEFAULT_TEMPERATURE,
        )
        
        # Add contexts and citations
        result.contexts = contexts
        result.citations = [
            {
                "source_index": i,
                "content": chunk.content[:200],
                "metadata": chunk.metadata,
                "score": retrieval_result.scores[i] if i < len(retrieval_result.scores) else 0,
            }
            for i, chunk in enumerate(retrieval_result.chunks)
        ]
        
        return result
    
    async def query(
        self,
        session: AsyncSession,
        query: str,
        k: int = None,
        strategy: str = "dense",
        system_prompt: str = None,
        temperature: float = None,
    ) -> Dict[str, Any]:
        """Complete RAG query: retrieve + generate"""
        
        start_time = time.time()
        
        # Retrieve
        retrieval = await self.retrieve(query, k, strategy)
        
        # Generate
        generation = await self.generate(query, retrieval, system_prompt, temperature)
        
        total_latency = (time.time() - start_time) * 1000
        
        return {
            "query": query,
            "answer": generation.answer,
            "contexts": generation.contexts,
            "citations": generation.citations,
            "retrieval": {
                "strategy": retrieval.strategy,
                "num_chunks": len(retrieval.chunks),
                "latency_ms": retrieval.latency_ms,
            },
            "generation": {
                "model": generation.model,
                "tokens_used": generation.tokens_used,
                "latency_ms": generation.latency_ms,
            },
            "total_latency_ms": total_latency,
            "timestamp": datetime.utcnow().isoformat(),
        }


# Singleton instance
rag_service = RAGService()