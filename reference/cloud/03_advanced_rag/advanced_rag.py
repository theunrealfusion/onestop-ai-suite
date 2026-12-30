"""
Tutorial 3: Advanced RAG Techniques

This module implements state-of-the-art RAG techniques:
1. HyDE (Hypothetical Document Embeddings)
2. Query Expansion & Rewriting (Multi-query, Step-back)
3. Re-ranking with Cross-Encoders
4. Hybrid Search (BM25 + Dense)
5. Parent-Child Retrieval (Small-to-Big)
6. Contextual Compression
7. Query Routing & Classification

References:
- HyDE: Gao et al., 2022 - https://arxiv.org/abs/2212.10496
- Cross-Encoder Re-ranking: Nogueira & Cho, 2019 - https://arxiv.org/abs/1901.04085
- Query2Doc: Wang et al., 2023 - https://arxiv.org/abs/2303.07678
- LangChain RAG Guide: https://python.langchain.com/docs/tutorials/rag/
"""

import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

from dotenv import load_dotenv
load_dotenv()

# Core imports
import chromadb
from chromadb.utils import embedding_functions
import numpy as np

# LangChain imports
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain.retrievers.document_compressors import LLMChainExtractor, EmbeddingsFilter
from langchain.storage import InMemoryStore

# Provider-specific imports
try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    import anthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    import google.generativeai as genai
    from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

try:
    from sentence_transformers import CrossEncoder
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    RANK_BM25_AVAILABLE = True
except ImportError:
    RANK_BM25_AVAILABLE = False


# ===========================================
# Configuration & Data Classes
# ===========================================

class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"

class EmbeddingProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"
    SENTENCE_TRANSFORMERS = "sentence_transformers"

@dataclass
class RAGConfig:
    """Configuration for RAG pipeline"""
    llm_provider: LLMProvider = LLMProvider.GEMINI
    embedding_provider: EmbeddingProvider = EmbeddingProvider.GEMINI
    chat_model: str = "gemini-2.0-flash-exp"
    embedding_model: str = "models/gemini-embedding-001"
    chunk_size: int = 1000
    chunk_overlap: int = 200
    top_k_retrieval: int = 10
    top_k_rerank: int = 5
    similarity_threshold: float = 0.7
    temperature: float = 0.7
    max_tokens: int = 4096
    use_hyde: bool = True
    use_query_expansion: bool = True
    use_reranking: bool = True
    use_hybrid_search: bool = True
    use_parent_child: bool = True
    use_contextual_compression: bool = True

@dataclass
class RetrievalResult:
    """Result from retrieval pipeline"""
    query: str
    documents: List[Document]
    scores: List[float]
    technique: str
    metadata: Dict[str, Any]


# ===========================================
# Embedding Providers
# ===========================================

class EmbeddingProviderFactory:
    """Factory for creating embedding providers"""
    
    @staticmethod
    def create(provider: EmbeddingProvider, model: str = None, **kwargs) -> Embeddings:
        if provider == EmbeddingProvider.OPENAI:
            if not OPENAI_AVAILABLE:
                raise ValueError("OpenAI not installed. Run: pip install openai langchain-openai")
            from langchain_openai import OpenAIEmbeddings
            return OpenAIEmbeddings(
                model=model or "text-embedding-3-small",
                api_key=os.getenv("OPENAI_API_KEY"),
                **kwargs
            )
        elif provider == EmbeddingProvider.ANTHROPIC:
            if not ANTHROPIC_AVAILABLE:
                raise ValueError("Anthropic not installed. Run: pip install anthropic")
            # Anthropic doesn't have official embeddings API yet
            # Fallback to sentence transformers
            return EmbeddingProviderFactory.create(EmbeddingProvider.SENTENCE_TRANSFORMERS)
        elif provider == EmbeddingProvider.GEMINI:
            if not GEMINI_AVAILABLE:
                raise ValueError("Google GenAI not installed. Run: pip install google-generativeai langchain-google-genai")
            return GoogleGenerativeAIEmbeddings(
                model=model or "models/gemini-embedding-001",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                **kwargs
            )
        elif provider == EmbeddingProvider.SENTENCE_TRANSFORMERS:
            if not SENTENCE_TRANSFORMERS_AVAILABLE:
                raise ValueError("Sentence transformers not installed. Run: pip install sentence-transformers")
            from langchain_community.embeddings import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(
                model_name=model or "sentence-transformers/all-MiniLM-L6-v2",
                **kwargs
            )
        else:
            raise ValueError(f"Unknown embedding provider: {provider}")


# ===========================================
# LLM Provider Factory
# ===========================================

class LLMProviderFactory:
    """Factory for creating LLM providers"""
    
    @staticmethod
    def create(provider: LLMProvider, model: str = None, **kwargs):
        if provider == LLMProvider.OPENAI:
            if not OPENAI_AVAILABLE:
                raise ValueError("OpenAI not installed")
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(
                model=model or "gpt-4o-mini",
                api_key=os.getenv("OPENAI_API_KEY"),
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.ANTHROPIC:
            if not ANTHROPIC_AVAILABLE:
                raise ValueError("Anthropic not installed")
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=model or "claude-3-haiku-20240307",
                api_key=os.getenv("ANTHROPIC_API_KEY"),
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.GEMINI:
            if not GEMINI_AVAILABLE:
                raise ValueError("Google GenAI not installed")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-2.0-flash-exp",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=kwargs.get("temperature", 0.7),
                max_output_tokens=kwargs.get("max_tokens", 4096),
            )
        else:
            raise ValueError(f"Unknown LLM provider: {provider}")


# ===========================================
# Technique 1: HyDE (Hypothetical Document Embeddings)
# Reference: Gao et al., 2022 - https://arxiv.org/abs/2212.10496
# ===========================================

class HyDERetriever:
    """
    HyDE: Generate hypothetical documents to improve retrieval.
    
    Instead of embedding the query directly:
    1. Ask LLM to generate a hypothetical answer
    2. Embed the hypothetical answer
    3. Use for retrieval
    
    This bridges the semantic gap between short queries and long documents.
    """
    
    def __init__(self, llm, embeddings, base_retriever):
        self.llm = llm
        self.embeddings = embeddings
        self.base_retriever = base_retriever
    
    def generate_hypothetical_document(self, query: str) -> str:
        """Generate a hypothetical answer/document for the query"""
        prompt = f"""Given the following question, write a detailed, comprehensive answer as if you were an expert writing a reference document. 
        The answer should be detailed and contain specific information that would help retrieve relevant documents.
        
        Question: {query}
        
        Hypothetical Answer:"""
        
        response = self.llm.invoke(prompt)
        return response.content
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """Retrieve using HyDE"""
        # Generate hypothetical document
        hypothetical_doc = self.generate_hypothetical_document(query)
        print(f"[HyDE] Generated hypothetical document ({len(hypothetical_doc)} chars)")
        
        # Embed hypothetical document and retrieve
        # For chromadb, we need to use the collection directly
        return self.base_retriever.invoke(hypothetical_doc)[:k]


# ===========================================
# Technique 2: Query Expansion & Rewriting
# References: 
# - Query2Doc: Wang et al., 2023 - https://arxiv.org/abs/2303.07678
# - LangChain MultiQueryRetriever: https://python.langchain.com/docs/how_to/multi_query_retriever/
# ===========================================

class QueryExpander:
    """
    Query expansion techniques for better retrieval coverage.
    
    Techniques:
    1. Multi-query: Generate multiple query variations
    2. Step-back: Ask broader question first
    3. Query rewriting: Reformulate for better retrieval
    """
    
    def __init__(self, llm):
        self.llm = llm
    
    def multi_query(self, query: str, n_queries: int = 3) -> List[str]:
        """Generate multiple query variations"""
        prompt = f"""You are an AI assistant tasked with generating multiple search queries for a retrieval system.
        Given the original query, generate {n_queries} different search queries that would help retrieve relevant documents.
        The queries should be diverse - some specific, some broad, some using different terminology.
        
        Original Query: {query}
        
        Generate {n_queries} search queries (one per line):"""
        
        response = self.llm.invoke(prompt)
        queries = [q.strip() for q in response.content.strip().split('\n') if q.strip()]
        return [query] + queries[:n_queries]  # Include original
    
    def step_back_query(self, query: str) -> str:
        """Generate a broader, step-back question"""
        prompt = f"""Given the specific question below, generate a broader, more general question that would help retrieve relevant background information.
        
        Specific Question: {query}
        
        Broader Question:"""
        
        response = self.llm.invoke(prompt)
        return response.content.strip()
    
    def rewrite_query(self, query: str) -> str:
        """Rewrite query for better retrieval"""
        prompt = f"""Rewrite the following query to be more effective for a semantic search system.
        Make it more specific, use better terminology, and structure it for optimal document retrieval.
        
        Original Query: {query}
        
        Rewritten Query:"""
        
        response = self.llm.invoke(prompt)
        return response.content.strip()


class ExpandedQueryRetriever:
    """Retriever that uses multiple query variations"""
    
    def __init__(self, base_retriever, query_expander: QueryExpander):
        self.base_retriever = base_retriever
        self.query_expander = query_expander
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """Retrieve using multiple query variations"""
        # Generate expanded queries
        queries = self.query_expander.multi_query(query, n_queries=3)
        step_back = self.query_expander.step_back_query(query)
        queries.append(step_back)
        
        print(f"[Query Expansion] Using {len(queries)} queries: {queries}")
        
        # Retrieve for each query and combine
        all_docs = []
        seen_content = set()
        
        for q in queries:
            docs = self.base_retriever.invoke(q)
            for doc in docs:
                content_hash = hash(doc.page_content[:200])
                if content_hash not in seen_content:
                    seen_content.add(content_hash)
                    all_docs.append(doc)
        
        return all_docs[:k]


# ===========================================
# Technique 3: Re-ranking with Cross-Encoders
# Reference: Nogueira & Cho, 2019 - https://arxiv.org/abs/1901.04085
# ===========================================

class CrossEncoderReranker:
    """
    Re-rank retrieved documents using a cross-encoder.
    
    Cross-encoders process query and document together (full attention),
    providing more accurate relevance scores than bi-encoders.
    
    Models:
    - cross-encoder/ms-marco-MiniLM-L-6-v2 (fast, good)
    - BAAI/bge-reranker-base (better quality)
    - BAAI/bge-reranker-large (best quality, slower)
    """
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_k: int = 5):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ValueError("sentence-transformers not installed")
        self.model = CrossEncoder(model_name)
        self.top_k = top_k
    
    def rerank(self, query: str, documents: List[Document], top_k: int = None) -> List[Tuple[Document, float]]:
        """Re-rank documents using cross-encoder"""
        if not documents:
            return []
        
        top_k = top_k or self.top_k
        
        # Prepare pairs for cross-encoder
        pairs = [(query, doc.page_content) for doc in documents]
        
        # Get scores
        scores = self.model.predict(pairs)
        
        # Combine and sort
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        print(f"[Re-ranking] Top {top_k} scores: {[f'{s:.4f}' for _, s in scored_docs[:top_k]]}")
        
        return scored_docs[:top_k]


# ===========================================
# Technique 4: Hybrid Search (BM25 + Dense)
# Reference: EnsembleRetriever in LangChain
# ===========================================

class HybridRetriever:
    """
    Hybrid search combining BM25 (sparse) and dense vector retrieval.
    
    BM25 excels at: exact keyword matches, rare terms, entity names
    Dense excels at: semantic similarity, paraphrases, conceptual matches
    
    Combining them captures both lexical and semantic relevance.
    """
    
    def __init__(self, documents: List[Document], dense_retriever, 
                 bm25_weight: float = 0.5, dense_weight: float = 0.5):
        self.documents = documents
        self.dense_retriever = dense_retriever
        
        # Create BM25 retriever
        if not RANK_BM25_AVAILABLE:
            raise ValueError("rank-bm25 not installed. Run: pip install rank-bm25")
        
        self.bm25_retriever = BM25Retriever.from_documents(documents)
        self.bm25_retriever.k = 10
        
        # Create ensemble retriever
        self.ensemble_retriever = EnsembleRetriever(
            retrievers=[self.bm25_retriever, self.dense_retriever],
            weights=[bm25_weight, dense_weight]
        )
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """Retrieve using hybrid search"""
        # Update k for both retrievers
        self.bm25_retriever.k = k * 2
        if hasattr(self.dense_retriever, 'search_kwargs'):
            self.dense_retriever.search_kwargs['k'] = k * 2
        
        results = self.ensemble_retriever.invoke(query)
        return results[:k]


# ===========================================
# Technique 5: Parent-Child Retrieval (Small-to-Big)
# Reference: LangChain ParentDocumentRetriever
# ===========================================

class ParentChildRetriever:
    """
    Parent-Child (Small-to-Big) Retrieval.
    
    Process:
    1. Split documents into small child chunks for retrieval
    2. Store mapping from child -> parent (larger chunk)
    3. At query time: retrieve child chunks, return parent chunks
    
    Benefits: Precise retrieval + rich context for generation
    """
    
    def __init__(self, documents: List[Document], embeddings, 
                 child_chunk_size: int = 400, parent_chunk_size: int = 2000):
        self.embeddings = embeddings
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size, chunk_overlap=50
        )
        self.parent_splitter = RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size, chunk_overlap=100
        )
        
        # Create parent documents
        self.parent_docs = self.parent_splitter.split_documents(documents)
        
        # Create child documents with parent mapping
        self.child_docs = []
        self.child_to_parent = {}
        
        for i, parent_doc in enumerate(self.parent_docs):
            children = self.child_splitter.split_documents([parent_doc])
            for j, child in enumerate(children):
                child_id = f"parent_{i}_child_{j}"
                child.metadata["parent_id"] = i
                child.metadata["child_id"] = child_id
                self.child_docs.append(child)
                self.child_to_parent[child_id] = parent_doc
        
        # Create vector store for children
        import chromadb
        from chromadb.utils import embedding_functions
        
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(
            name="parent_child_demo",
            embedding_function=embedding_functions.DefaultEmbeddingFunction()
        )
        
        # Add child documents
        child_texts = [doc.page_content for doc in self.child_docs]
        child_ids = [doc.metadata["child_id"] for doc in self.child_docs]
        child_metadatas = [doc.metadata for doc in self.child_docs]
        
        self.collection.add(
            documents=child_texts,
            ids=child_ids,
            metadatas=child_metadatas
        )
        
        print(f"[Parent-Child] Created {len(self.parent_docs)} parents, {len(self.child_docs)} children")
    
    def retrieve(self, query: str, k: int = 5) -> List[Document]:
        """Retrieve child chunks, return parent chunks"""
        # Query child collection
        results = self.collection.query(
            query_texts=[query],
            n_results=k * 2  # Get more children to find unique parents
        )
        
        # Get unique parent documents
        parent_ids = set()
        parent_docs = []
        
        for metadata in results["metadatas"][0]:
            parent_id = metadata.get("parent_id")
            if parent_id is not None and parent_id not in parent_ids:
                parent_ids.add(parent_id)
                parent_docs.append(self.parent_docs[parent_id])
        
        print(f"[Parent-Child] Retrieved {len(parent_docs)} unique parents from {len(results['ids'][0])} children")
        return parent_docs[:k]


# ===========================================
# Technique 6: Contextual Compression
# Reference: LangChain ContextualCompressionRetriever
# ===========================================

class ContextualCompressor:
    """
    Extract only relevant portions from retrieved documents.
    
    Methods:
    1. LLM-based extraction: Use LLM to extract relevant sentences
    2. Embedding-based filtering: Filter by similarity to query
    """
    
    def __init__(self, llm, embeddings, method: str = "llm"):
        self.llm = llm
        self.embeddings = embeddings
        self.method = method
        
        if method == "llm":
            self.compressor = LLMChainExtractor.from_llm(llm)
        elif method == "embedding":
            self.compressor = EmbeddingsFilter(
                embeddings=embeddings,
                similarity_threshold=0.76
            )
    
    def compress(self, query: str, documents: List[Document]) -> List[Document]:
        """Compress documents to relevant portions"""
        compressed = self.compressor.compress_documents(documents, query)
        print(f"[Contextual Compression] {len(documents)} docs -> {len(compressed)} compressed")
        return compressed


# ===========================================
# Technique 7: Query Router / Classifier
# ===========================================

class QueryRouter:
    """
    Route queries to appropriate retrieval strategies.
    
    Query types:
    - factual: Direct fact lookup -> HyDE + Dense
    - analytical: Complex reasoning -> Multi-query + Re-rank
    - creative: Generation tasks -> Parent-child + Compression
    - comparative: Compare entities -> Hybrid + Re-rank
    """
    
    def __init__(self, llm):
        self.llm = llm
        self.classification_prompt = """Classify the following query into one of these categories:
        - factual: Simple fact-seeking question (e.g., "What is the capital of France?")
        - analytical: Requires analysis, synthesis, or multi-step reasoning
        - creative: Asks for generation, writing, or creative output
        - comparative: Asks to compare two or more things
        
        Query: {query}
        
        Category:"""
    
    def classify(self, query: str) -> str:
        """Classify query type"""
        prompt = self.classification_prompt.format(query=query)
        response = self.llm.invoke(prompt)
        category = response.content.strip().lower()
        
        # Validate category
        valid_categories = ["factual", "analytical", "creative", "comparative"]
        for cat in valid_categories:
            if cat in category:
                return cat
        return "factual"  # default
    
    def get_strategy(self, query_type: str) -> Dict[str, bool]:
        """Get retrieval strategy for query type"""
        strategies = {
            "factual": {
                "use_hyde": True,
                "use_query_expansion": False,
                "use_reranking": True,
                "use_hybrid_search": False,
                "use_parent_child": False,
                "use_compression": True,
            },
            "analytical": {
                "use_hyde": True,
                "use_query_expansion": True,
                "use_reranking": True,
                "use_hybrid_search": True,
                "use_parent_child": True,
                "use_compression": False,
            },
            "creative": {
                "use_hyde": False,
                "use_query_expansion": True,
                "use_reranking": False,
                "use_hybrid_search": True,
                "use_parent_child": True,
                "use_compression": True,
            },
            "comparative": {
                "use_hyde": True,
                "use_query_expansion": True,
                "use_reranking": True,
                "use_hybrid_search": True,
                "use_parent_child": False,
                "use_compression": True,
            }
        }
        return strategies.get(query_type, strategies["factual"])


# ===========================================
# Main Advanced RAG Pipeline
# ===========================================

class AdvancedRAGPipeline:
    """
    Complete advanced RAG pipeline combining all techniques.
    
    Flow:
    1. Query Classification (Routing)
    2. Query Expansion (Multi-query, Step-back)
    3. HyDE (Hypothetical Document Embeddings)
    4. Hybrid Retrieval (BM25 + Dense)
    5. Parent-Child Retrieval (if enabled)
    6. Cross-Encoder Re-ranking
    7. Contextual Compression
    8. Generation with LLM
    """
    
    def __init__(self, config: RAGConfig, documents: List[Document]):
        self.config = config
        self.documents = documents
        
        # Initialize providers
        self.embeddings = EmbeddingProviderFactory.create(
            config.embedding_provider, config.embedding_model
        )
        self.llm = LLMProviderFactory.create(
            config.llm_provider, config.chat_model,
            temperature=config.temperature,
            max_tokens=config.max_tokens
        )
        
        # Initialize components
        self.query_expander = QueryExpander(self.llm)
        self.query_router = QueryRouter(self.llm)
        self.reranker = CrossEncoderReranker(top_k=config.top_k_rerank)
        self.compressor = ContextualCompressor(self.llm, self.embeddings, method="llm")
        
        # Create base retriever (ChromaDB)
        self._setup_vector_store()
        
        # Initialize advanced retrievers
        self.hyde_retriever = HyDERetriever(self.llm, self.embeddings, self.base_retriever)
        self.expanded_retriever = ExpandedQueryRetriever(self.base_retriever, self.query_expander)
        
        if config.use_hybrid_search:
            self.hybrid_retriever = HybridRetriever(documents, self.base_retriever)
        
        if config.use_parent_child:
            self.parent_child_retriever = ParentChildRetriever(documents, self.embeddings)
    
    def _setup_vector_store(self):
        """Setup ChromaDB vector store"""
        self.client = chromadb.Client()
        
        # Use default embedding function for Chroma (we'll add embeddings manually)
        from chromadb.utils import embedding_functions
        
        self.collection = self.client.get_or_create_collection(
            name="advanced_rag_demo"
        )
        
        # Add documents with embeddings
        texts = [doc.page_content for doc in self.documents]
        ids = [f"doc_{i}" for i in range(len(texts))]
        metadatas = [doc.metadata for doc in self.documents]
        
        # Generate embeddings
        embeddings = self.embeddings.embed_documents(texts)
        
        self.collection.add(
            documents=texts,
            ids=ids,
            embeddings=embeddings,
            metadatas=metadatas
        )
        
        # Create base retriever
        class ChromaRetriever(BaseRetriever):
            def __init__(self, collection, embeddings, k=10):
                super().__init__()
                self._collection = collection
                self._embeddings = embeddings
                self._k = k
            
            def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
                query_embedding = self._embeddings.embed_query(query)
                results = self._collection.query(
                    query_embeddings=[query_embedding],
                    n_results=self._k
                )
                
                docs = []
                for i, doc_text in enumerate(results["documents"][0]):
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    docs.append(Document(page_content=doc_text, metadata=metadata))
                return docs
        
        self.base_retriever = ChromaRetriever(self.collection, self.embeddings, k=self.config.top_k_retrieval)
    
    def retrieve(self, query: str) -> RetrievalResult:
        """Main retrieval pipeline"""
        print(f"\n{'='*60}")
        print(f"QUERY: {query}")
        print(f"{'='*60}")
        
        # Step 1: Query Classification
        query_type = self.query_router.classify(query)
        strategy = self.query_router.get_strategy(query_type)
        print(f"[Router] Query type: {query_type}")
        print(f"[Router] Strategy: {strategy}")
        
        # Step 2: Choose retrieval method based on strategy
        retrieved_docs = []
        
        if strategy["use_hyde"] and self.config.use_hyde:
            print("\n[Step] HyDE Retrieval")
            retrieved_docs = self.hyde_retriever.retrieve(query, k=self.config.top_k_retrieval)
        
        elif strategy["use_query_expansion"] and self.config.use_query_expansion:
            print("\n[Step] Query Expansion Retrieval")
            retrieved_docs = self.expanded_retriever.retrieve(query, k=self.config.top_k_retrieval)
        
        elif strategy["use_hybrid_search"] and self.config.use_hybrid_search:
            print("\n[Step] Hybrid Search Retrieval")
            retrieved_docs = self.hybrid_retriever.retrieve(query, k=self.config.top_k_retrieval)
        
        elif strategy["use_parent_child"] and self.config.use_parent_child:
            print("\n[Step] Parent-Child Retrieval")
            retrieved_docs = self.parent_child_retriever.retrieve(query, k=self.config.top_k_retrieval)
        
        else:
            print("\n[Step] Base Dense Retrieval")
            retrieved_docs = self.base_retriever.invoke(query)
        
        print(f"[Retrieval] Got {len(retrieved_docs)} documents")
        
        # Step 3: Re-ranking
        if strategy["use_reranking"] and self.config.use_reranking and retrieved_docs:
            print("\n[Step] Cross-Encoder Re-ranking")
            reranked = self.reranker.rerank(query, retrieved_docs, top_k=self.config.top_k_rerank)
            retrieved_docs = [doc for doc, score in reranked]
        
        # Step 4: Contextual Compression
        if strategy["use_compression"] and self.config.use_contextual_compression and retrieved_docs:
            print("\n[Step] Contextual Compression")
            retrieved_docs = self.compressor.compress(query, retrieved_docs)
        
        return RetrievalResult(
            query=query,
            documents=retrieved_docs,
            scores=[1.0] * len(retrieved_docs),  # Placeholder
            technique=query_type,
            metadata={"strategy": strategy, "query_type": query_type}
        )
    
    def generate_answer(self, query: str, retrieval_result: RetrievalResult) -> str:
        """Generate final answer using retrieved context"""
        context = "\n\n".join([doc.page_content for doc in retrieval_result.documents])
        
        prompt = f"""You are a helpful AI assistant. Use the following context to answer the question.
        If the context doesn't contain enough information, say so and use your general knowledge.
        
        Context:
        {context}
        
        Question: {query}
        
        Answer:"""
        
        response = self.llm.invoke(prompt)
        return response.content


# ===========================================
# Demo / Main Function
# ===========================================

def load_sample_documents() -> List[Document]:
    """Load sample documents for demonstration"""
    docs = [
        Document(
            page_content="""Retrieval-Augmented Generation (RAG) is a technique that combines information retrieval 
            with generative models. It works by retrieving relevant documents from a knowledge base and using them 
            as context for a language model to generate answers. This approach grounds the model's responses in 
            factual information and reduces hallucinations. RAG was introduced by Lewis et al. (2020) at Meta AI.
            
            The basic RAG pipeline consists of: 1) Document ingestion and chunking, 2) Embedding generation and 
            storage in a vector database, 3) Query embedding and similarity search, 4) Context retrieval, 
            5) Answer generation with retrieved context.""",
            metadata={"source": "rag_intro", "topic": "rag_basics"}
        ),
        Document(
            page_content="""HyDE (Hypothetical Document Embeddings) is a zero-shot dense retrieval technique 
            introduced by Gao et al. (2022). Instead of embedding the query directly, HyDE first prompts an LLM 
            to generate a hypothetical document that would answer the query. This hypothetical document is then 
            embedded and used for retrieval. The key insight is that the hypothetical document bridges the 
            semantic gap between short queries and long documents, improving retrieval accuracy without 
            requiring relevance labels for training.""",
            metadata={"source": "hyde_paper", "topic": "advanced_rag"}
        ),
        Document(
            page_content="""Cross-encoder re-ranking uses a transformer model that processes the query and 
            document together with full self-attention. This allows the model to capture fine-grained 
            interactions between query and document terms. Popular models include cross-encoder/ms-marco-MiniLM-L-6-v2 
            and BAAI/bge-reranker-base. The typical approach is to first retrieve top-K candidates with a fast 
            bi-encoder (like sentence transformers), then re-rank the top-K with the cross-encoder for higher 
            accuracy.""",
            metadata={"source": "reranking_paper", "topic": "advanced_rag"}
        ),
        Document(
            page_content="""Hybrid search combines sparse retrieval (BM25) with dense vector retrieval. 
            BM25 excels at exact keyword matching and rare term retrieval, while dense embeddings excel at 
            semantic similarity and paraphrase matching. The combination captures both lexical and semantic 
            relevance. LangChain's EnsembleRetriever implements this with configurable weights. Typical weights 
            are 0.5/0.5 or 0.3/0.7 (BM25/dense) depending on the domain.""",
            metadata={"source": "hybrid_search", "topic": "advanced_rag"}
        ),
        Document(
            page_content="""Parent-Child retrieval (also called Small-to-Big) addresses the chunking dilemma. 
            Small chunks enable precise retrieval but lose context; large chunks preserve context but reduce 
            retrieval precision. The solution: index small child chunks for retrieval, but return their larger 
            parent chunks for generation. This preserves both precision and context. Implementation involves 
            creating parent chunks (e.g., 2000 tokens), splitting them into child chunks (e.g., 400 tokens), 
            and maintaining a mapping from child to parent.""",
            metadata={"source": "parent_child", "topic": "advanced_rag"}
        ),
        Document(
            page_content="""Contextual compression extracts only the relevant portions of retrieved documents. 
            Instead of feeding entire documents to the LLM (wasting tokens and introducing noise), compression 
            identifies and extracts only the sentences or passages relevant to the query. Methods include: 
            LLM-based extraction (using an LLM to identify relevant text) and embedding-based filtering 
            (keeping only chunks above a similarity threshold). This reduces token usage and improves answer quality.""",
            metadata={"source": "compression", "topic": "advanced_rag"}
        ),
        Document(
            page_content="""Query expansion techniques improve retrieval by generating multiple query variations. 
            Multi-query retrieval generates several related queries and combines results. Step-back prompting 
            asks a broader question first to retrieve background context. Query rewriting reformulates the query 
            for better retrieval performance. Query2Doc (Wang et al., 2023) uses LLMs to generate pseudo-documents 
            for query expansion. These techniques are especially helpful for ambiguous or underspecified queries.""",
            metadata={"source": "query_expansion", "topic": "advanced_rag"}
        ),
        Document(
            page_content="""Andrej Karpathy's "Zero to Hero" neural networks course (https://github.com/karpathy/nn-zero-to-hero) 
            provides foundational education on building neural networks from scratch. His later work on LLM training 
            (https://github.com/karpathy/llm.c) demonstrates training GPT-2 from scratch in C/CUDA. These resources 
            are essential for understanding the fundamentals behind modern LLMs and RAG systems. Karpathy emphasizes 
            understanding from first principles: backpropagation, attention mechanisms, transformer architecture, 
            and training dynamics.""",
            metadata={"source": "karpathy_resources", "topic": "education"}
        ),
        Document(
            page_content="""Vector databases for RAG: ChromaDB (open-source, easy to start), FAISS (Facebook AI 
            Similarity Search, high performance), Pinecone (managed, production-ready), Weaviate (open-source, 
            GraphQL API), Qdrant (open-source, Rust-based, high performance). Key considerations: scalability, 
            filtering capabilities, hybrid search support, persistence, and integration with LangChain/LlamaIndex. 
            For development: ChromaDB or FAISS. For production: Pinecone, Weaviate, or Qdrant.""",
            metadata={"source": "vector_dbs", "topic": "infrastructure"}
        ),
        Document(
            page_content="""RAG Evaluation with RAGAS: RAGAS (RAG Assessment) provides metrics for evaluating 
            RAG systems without human annotations. Key metrics: Faithfulness (factual consistency with context), 
            Answer Relevancy (relevance to question), Context Precision (relevant context ranked high), 
            Context Recall (all relevant context retrieved), Context Relevancy (retrieved context relevance). 
            These metrics use LLMs as judges to assess quality automatically.""",
            metadata={"source": "ragas_eval", "topic": "evaluation"}
        ),
    ]
    return docs


def run_demo():
    """Run advanced RAG demonstration"""
    print("🚀 Starting Advanced RAG Demo")
    print("=" * 60)
    
    # Load documents
    documents = load_sample_documents()
    print(f"Loaded {len(documents)} documents")
    
    # Configuration
    config = RAGConfig(
        llm_provider=LLMProvider.GEMINI,
        embedding_provider=EmbeddingProvider.GEMINI,
        chat_model="gemini-2.0-flash-exp",
        embedding_model="models/gemini-embedding-001",
        top_k_retrieval=10,
        top_k_rerank=5,
        use_hyde=True,
        use_query_expansion=True,
        use_reranking=True,
        use_hybrid_search=True,
        use_parent_child=True,
        use_contextual_compression=True,
    )
    
    # Initialize pipeline
    pipeline = AdvancedRAGPipeline(config, documents)
    
    # Test queries
    test_queries = [
        "What is HyDE and how does it improve retrieval?",  # factual
        "Compare HyDE with traditional query embedding for RAG",  # comparative
        "Explain how cross-encoder re-ranking works and why it's better than bi-encoder only",  # analytical
        "Write a tutorial on building a RAG system with hybrid search",  # creative
    ]
    
    for query in test_queries:
        # Retrieve
        result = pipeline.retrieve(query)
        
        # Generate answer
        answer = pipeline.generate_answer(query, result)
        
        print(f"\n{'─'*60}")
        print(f"ANSWER:")
        print(f"{'─'*60}")
        print(answer)
        print(f"\n{'─'*60}")
        print(f"SOURCES ({len(result.documents)} documents):")
        for i, doc in enumerate(result.documents):
            source = doc.metadata.get("source", "unknown")
            topic = doc.metadata.get("topic", "unknown")
            print(f"  {i+1}. {source} ({topic}) - {doc.page_content[:100]}...")
        print(f"{'='*60}\n")


if __name__ == "__main__":
    run_demo()