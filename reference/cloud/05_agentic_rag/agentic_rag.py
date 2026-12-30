"""
Tutorial 5: Agentic RAG (Agents with Retrieval)

This module implements agentic RAG combining agents with retrieval:
1. Adaptive Retrieval - Agent chooses retrieval strategy
2. Multi-hop Retrieval - Chain multiple retrieval steps
3. Self-Correction (Self-RAG) - Agent critiques and improves
4. Tool-augmented RAG - Combine retrieval with calculator, code, search
5. LangGraph Implementation - Production-ready workflows

References:
- Self-RAG: Asai et al., 2023 - https://arxiv.org/abs/2310.11511
- Reflexion: Shinn et al., 2023 - https://arxiv.org/abs/2303.11366
- CRAG: Yan et al., 2024 - https://arxiv.org/abs/2401.15884
- LangGraph RAG: https://langchain-ai.github.io/langgraph/tutorials/rag/
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Optional, Literal, Annotated, Sequence, TypedDict
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

from dotenv import load_dotenv
load_dotenv()

# Core imports
import chromadb
from chromadb.utils import embedding_functions

# LangChain imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, Field

# Provider imports
try:
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_anthropic import ChatAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
    GEMINI_AVAILABLE = True
except ImportError:
    GEMINI_AVAILABLE = False

# LangGraph
try:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
    from langgraph.checkpoint.memory import MemorySaver
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False

# Advanced RAG components
try:
    from sentence_transformers import CrossEncoder
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False

try:
    from rank_bm25 import BM25Okapi
    from langchain_community.retrievers import BM25Retriever
    from langchain.retrievers import EnsembleRetriever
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

class RetrievalStrategy(str, Enum):
    DENSE = "dense"
    HYDE = "hyde"
    HYBRID = "hybrid"
    MULTI_QUERY = "multi_query"
    PARENT_CHILD = "parent_child"

class AgenticRAGConfig(BaseModel):
    """Configuration for Agentic RAG"""
    llm_provider: LLMProvider = LLMProvider.GEMINI
    chat_model: str = "gemini-2.0-flash-exp"
    embedding_provider: LLMProvider = LLMProvider.GEMINI
    embedding_model: str = "models/gemini-embedding-001"
    temperature: float = 0.3
    max_tokens: int = 4096
    max_iterations: int = 8
    top_k_retrieval: int = 8
    top_k_rerank: int = 4
    enable_self_correction: bool = True
    enable_multi_hop: bool = True
    enable_tools: bool = True
    retrieval_strategies: List[RetrievalStrategy] = [
        RetrievalStrategy.DENSE,
        RetrievalStrategy.HYDE,
        RetrievalStrategy.HYBRID,
    ]


# ===========================================
# State Definitions (for LangGraph)
# ===========================================

class AgenticRAGState(TypedDict):
    """State for Agentic RAG workflow"""
    messages: Annotated[Sequence[BaseMessage], "Conversation messages"]
    query: str
    retrieved_docs: List[Document]
    retrieval_history: List[Dict[str, Any]]
    current_strategy: str
    iteration: int
    critique: str
    needs_more_retrieval: bool
    final_answer: str
    sub_questions: List[str]
    current_sub_question: int


# ===========================================
# Embedding & LLM Factories
# ===========================================

class EmbeddingFactory:
    @staticmethod
    def create(provider: LLMProvider, model: str = None):
        if provider == LLMProvider.OPENAI:
            if not OPENAI_AVAILABLE:
                raise ValueError("OpenAI not installed")
            return OpenAIEmbeddings(
                model=model or "text-embedding-3-small",
                api_key=os.getenv("OPENAI_API_KEY"),
            )
        elif provider == LLMProvider.GEMINI:
            if not GEMINI_AVAILABLE:
                raise ValueError("Google GenAI not installed")
            return GoogleGenerativeAIEmbeddings(
                model=model or "models/gemini-embedding-001",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
            )
        else:
            # Fallback to sentence transformers
            from langchain_community.embeddings import HuggingFaceEmbeddings
            return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


class LLMFactory:
    @staticmethod
    def create(provider: LLMProvider, model: str = None, **kwargs):
        if provider == LLMProvider.OPENAI:
            if not OPENAI_AVAILABLE:
                raise ValueError("OpenAI not installed")
            return ChatOpenAI(
                model=model or "gpt-4o-mini",
                api_key=os.getenv("OPENAI_API_KEY"),
                temperature=kwargs.get("temperature", 0.3),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.ANTHROPIC:
            if not ANTHROPIC_AVAILABLE:
                raise ValueError("Anthropic not installed")
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(
                model=model or "claude-3-haiku-20240307",
                api_key=os.getenv("ANTHROPIC_API_KEY"),
                temperature=kwargs.get("temperature", 0.3),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.GEMINI:
            if not GEMINI_AVAILABLE:
                raise ValueError("Google GenAI not installed")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-2.0-flash-exp",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=kwargs.get("temperature", 0.3),
                max_output_tokens=kwargs.get("max_tokens", 4096),
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")


# ===========================================
# Retrieval Strategies
# ===========================================

class RetrievalStrategyBase(ABC):
    """Base class for retrieval strategies"""
    
    def __init__(self, config: AgenticRAGConfig, collection, embeddings):
        self.config = config
        self.collection = collection
        self.embeddings = embeddings
    
    @abstractmethod
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        pass


class DenseRetrieval(RetrievalStrategyBase):
    """Standard dense vector retrieval"""
    
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        k = k or self.config.top_k_retrieval
        query_embedding = self.embeddings.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k
        )
        
        docs = []
        for i, doc_text in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            docs.append(Document(page_content=doc_text, metadata=metadata))
        
        print(f"[Dense Retrieval] Retrieved {len(docs)} docs")
        return docs


class HyDERetrieval(RetrievalStrategyBase):
    """HyDE: Hypothetical Document Embeddings"""
    
    def __init__(self, config: AgenticRAGConfig, collection, embeddings, llm):
        super().__init__(config, collection, embeddings)
        self.llm = llm
    
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        k = k or self.config.top_k_retrieval
        
        # Generate hypothetical document
        hyde_prompt = f"""Write a detailed, comprehensive passage that would answer this question.
        Include specific facts, names, dates, and technical details.
        
        Question: {query}
        
        Hypothetical Answer:"""
        
        response = self.llm.invoke(hyde_prompt)
        hypothetical_doc = response.content
        
        print(f"[HyDE] Generated hypothetical doc ({len(hypothetical_doc)} chars)")
        
        # Embed and retrieve
        hyp_embedding = self.embeddings.embed_query(hypothetical_doc)
        results = self.collection.query(
            query_embeddings=[hyp_embedding],
            n_results=k
        )
        
        docs = []
        for i, doc_text in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            metadata["hyde_query"] = query
            docs.append(Document(page_content=doc_text, metadata=metadata))
        
        return docs


class HybridRetrieval(RetrievalStrategyBase):
    """Hybrid BM25 + Dense retrieval"""
    
    def __init__(self, config: AgenticRAGConfig, collection, embeddings, documents: List[Document]):
        super().__init__(config, collection, embeddings)
        self.documents = documents
        self.dense_retriever = DenseRetrieval(config, collection, embeddings)
        
        if RANK_BM25_AVAILABLE:
            self.bm25_retriever = BM25Retriever.from_documents(documents)
            self.bm25_retriever.k = k or config.top_k_retrieval
    
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        k = k or self.config.top_k_retrieval
        
        if not RANK_BM25_AVAILABLE:
            print("[Hybrid] BM25 not available, falling back to dense")
            return self.dense_retriever.retrieve(query, k)
        
        # Get results from both
        dense_docs = self.dense_retriever.retrieve(query, k)
        self.bm25_retriever.k = k
        bm25_docs = self.bm25_retriever.invoke(query)
        
        # Combine and deduplicate
        all_docs = dense_docs + bm25_docs
        seen = set()
        unique_docs = []
        for doc in all_docs:
            content_hash = hash(doc.page_content[:200])
            if content_hash not in seen:
                seen.add(content_hash)
                unique_docs.append(doc)
        
        print(f"[Hybrid] Dense: {len(dense_docs)}, BM25: {len(bm25_docs)}, Unique: {len(unique_docs)}")
        return unique_docs[:k]


class MultiQueryRetrieval(RetrievalStrategyBase):
    """Multi-query expansion retrieval"""
    
    def __init__(self, config: AgenticRAGConfig, collection, embeddings, llm):
        super().__init__(config, collection, embeddings)
        self.llm = llm
    
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        k = k or self.config.top_k_retrieval
        
        # Generate multiple queries
        mq_prompt = f"""Generate 3 diverse search queries for this question.
        Include: 1 paraphrase, 1 broader query, 1 specific aspect query.
        
        Original: {query}
        
        Queries (one per line):"""
        
        response = self.llm.invoke(mq_prompt)
        queries = [query] + [q.strip() for q in response.content.strip().split('\n') if q.strip()][:3]
        
        print(f"[Multi-Query] Using queries: {queries}")
        
        # Retrieve for each query
        all_docs = []
        seen = set()
        
        for q in queries:
            q_embedding = self.embeddings.embed_query(q)
            results = self.collection.query(
                query_embeddings=[q_embedding],
                n_results=k
            )
            
            for i, doc_text in enumerate(results["documents"][0]):
                content_hash = hash(doc_text[:200])
                if content_hash not in seen:
                    seen.add(content_hash)
                    metadata = results["metadatas"][0][i] if results["metadatas"] else {}
                    metadata["source_query"] = q
                    all_docs.append(Document(page_content=doc_text, metadata=metadata))
        
        return all_docs[:k]


class ParentChildRetrieval(RetrievalStrategyBase):
    """Parent-Child (Small-to-Big) retrieval"""
    
    def __init__(self, config: AgenticRAGConfig, collection, embeddings, parent_docs: List[Document]):
        super().__init__(config, collection, embeddings)
        self.parent_docs = parent_docs
        self.child_splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
        self._setup_child_index()
    
    def _setup_child_index(self):
        """Create child chunks index"""
        self.child_docs = []
        self.child_to_parent = {}
        
        for i, parent in enumerate(self.parent_docs):
            children = self.child_splitter.split_documents([parent])
            for j, child in enumerate(children):
                child_id = f"p{i}_c{j}"
                child.metadata["parent_idx"] = i
                child.metadata["child_id"] = child_id
                self.child_docs.append(child)
                self.child_to_parent[child_id] = parent
        
        print(f"[Parent-Child] {len(self.parent_docs)} parents -> {len(self.child_docs)} children")
    
    def retrieve(self, query: str, k: int = None) -> List[Document]:
        k = k or self.config.top_k_retrieval
        
        # Search children
        query_embedding = self.embeddings.embed_query(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k * 2
        )
        
        # Get unique parents
        parent_indices = set()
        parent_docs = []
        
        for metadata in results["metadatas"][0]:
            parent_idx = metadata.get("parent_idx")
            if parent_idx is not None and parent_idx not in parent_indices:
                parent_indices.add(parent_idx)
                parent_docs.append(self.parent_docs[parent_idx])
        
        print(f"[Parent-Child] Retrieved {len(parent_docs)} unique parents")
        return parent_docs[:k]


# ===========================================
# Re-ranker
# ===========================================

class CrossEncoderReranker:
    """Cross-encoder re-ranking for improved relevance"""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2", top_k: int = 4):
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ValueError("sentence-transformers not installed")
        self.model = CrossEncoder(model_name)
        self.top_k = top_k
    
    def rerank(self, query: str, documents: List[Document], top_k: int = None) -> List[Document]:
        if not documents:
            return []
        
        top_k = top_k or self.top_k
        pairs = [(query, doc.page_content) for doc in documents]
        scores = self.model.predict(pairs)
        
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        print(f"[Re-rank] Top scores: {[f'{s:.4f}' for _, s in scored_docs[:top_k]]}")
        return [doc for doc, _ in scored_docs[:top_k]]


# ===========================================
# Tools for Agent
# ===========================================

class CalculatorInput(BaseModel):
    expression: str = Field(description="Mathematical expression")

@tool("calculator")
def calculator_tool(expression: str) -> str:
    """Evaluate mathematical expressions."""
    import math
    try:
        allowed = set("0123456789+-*/().% ")
        if not all(c in allowed for c in expression):
            return "Error: Invalid characters"
        result = eval(expression, {"__builtins__": {}}, {k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
        return str(result)
    except Exception as e:
        return f"Error: {e}"


class SearchInput(BaseModel):
    query: str = Field(description="Search query")

@tool("web_search")
def web_search_tool(query: str) -> str:
    """Search the web (mock implementation)."""
    return f"[Mock Search] Results for '{query}':\n1. Info about {query}\n2. More details on {query}\n3. Related topic"


AGENT_TOOLS = {
    "calculator": calculator_tool,
    "web_search": web_search_tool,
}


# ===========================================
# Agentic RAG Nodes (LangGraph)
# ===========================================

def create_retrieval_strategy(strategy: RetrievalStrategy, config, collection, embeddings, llm, documents, parent_docs):
    """Factory for retrieval strategies"""
    if strategy == RetrievalStrategy.DENSE:
        return DenseRetrieval(config, collection, embeddings)
    elif strategy == RetrievalStrategy.HYDE:
        return HyDERetrieval(config, collection, embeddings, llm)
    elif strategy == RetrievalStrategy.HYBRID:
        return HybridRetrieval(config, collection, embeddings, documents)
    elif strategy == RetrievalStrategy.MULTI_QUERY:
        return MultiQueryRetrieval(config, collection, embeddings, llm)
    elif strategy == RetrievalStrategy.PARENT_CHILD:
        return ParentChildRetrieval(config, collection, embeddings, parent_docs)
    else:
        return DenseRetrieval(config, collection, embeddings)


def router_node(state: AgenticRAGState, config: AgenticRAGConfig, llm) -> Dict[str, Any]:
    """Route query: decide retrieval strategy or answer directly"""
    
    route_prompt = f"""Analyze this query and decide the best approach:
    
    Query: {state['query']}
    
    Options:
    1. ANSWER_DIRECTLY - Simple factual question, no retrieval needed
    2. RETRIEVE - Needs knowledge base retrieval
    3. USE_TOOLS - Needs calculator, search, or other tools
    4. MULTI_HOP - Complex question needing multiple retrievals
    
    Respond with just the option name and brief reasoning."""
    
    response = llm.invoke([
        SystemMessage(content="You are a query router for an Agentic RAG system."),
        HumanMessage(content=route_prompt)
    ])
    
    decision = response.content.strip().upper()
    print(f"[Router] Decision: {decision}")
    
    # Parse decision
    if "ANSWER_DIRECTLY" in decision:
        return {"current_strategy": "direct", "needs_more_retrieval": False}
    elif "MULTI_HOP" in decision:
        return {"current_strategy": "multi_hop", "needs_more_retrieval": True}
    elif "USE_TOOLS" in decision:
        return {"current_strategy": "tools", "needs_more_retrieval": True}
    else:
        return {"current_strategy": "retrieve", "needs_more_retrieval": True}


def retrieval_node(state: AgenticRAGState, config: AgenticRAGConfig, 
                   collection, embeddings, llm, documents, parent_docs, 
                   reranker) -> Dict[str, Any]:
    """Execute retrieval based on strategy"""
    
    strategy_name = state.get("current_strategy", "dense")
    iteration = state.get("iteration", 0)
    
    # Select strategy
    if strategy_name == "multi_hop" and iteration == 0:
        # First hop: use multi-query
        strategy = RetrievalStrategy.MULTI_QUERY
    elif strategy_name == "hyde":
        strategy = RetrievalStrategy.HYDE
    elif strategy_name == "hybrid":
        strategy = RetrievalStrategy.HYBRID
    elif strategy_name == "parent_child":
        strategy = RetrievalStrategy.PARENT_CHILD
    else:
        strategy = RetrievalStrategy.DENSE
    
    retriever = create_retrieval_strategy(
        strategy, config, collection, embeddings, llm, documents, parent_docs
    )
    
    query = state["query"]
    if state.get("sub_questions") and state.get("current_sub_question", 0) < len(state["sub_questions"]):
        query = state["sub_questions"][state["current_sub_question"]]
    
    # Retrieve
    docs = retriever.retrieve(query, config.top_k_retrieval)
    
    # Re-rank
    if reranker and docs:
        docs = reranker.rerank(query, docs, config.top_k_rerank)
    
    # Update history
    history = state.get("retrieval_history", [])
    history.append({
        "iteration": iteration,
        "strategy": strategy.value,
        "query": query,
        "num_docs": len(docs),
    })
    
    return {
        "retrieved_docs": docs,
        "retrieval_history": history,
        "iteration": iteration + 1,
    }


def generate_node(state: AgenticRAGState, llm) -> Dict[str, Any]:
    """Generate answer from retrieved context"""
    
    query = state["query"]
    docs = state.get("retrieved_docs", [])
    
    context = "\n\n".join([f"[Doc {i+1}] {doc.page_content}" for i, doc in enumerate(docs)])
    
    gen_prompt = f"""Answer the question using the provided context.
    If context is insufficient, say so and use general knowledge.
    Cite sources using [Doc N] format.
    
    Context:
    {context}
    
    Question: {query}
    
    Answer:"""
    
    response = llm.invoke([
        SystemMessage(content="You are a helpful assistant that answers questions using retrieved context."),
        HumanMessage(content=gen_prompt)
    ])
    
    return {"final_answer": response.content}


def critique_node(state: AgenticRAGState, config: AgenticRAGConfig, llm) -> Dict[str, Any]:
    """Self-correction: critique the answer and retrieval"""
    
    if not config.enable_self_correction:
        return {"needs_more_retrieval": False, "critique": ""}
    
    query = state["query"]
    answer = state.get("final_answer", "")
    docs = state.get("retrieved_docs", [])
    iteration = state.get("iteration", 0)
    
    if iteration >= config.max_iterations:
        return {"needs_more_retrieval": False, "critique": "Max iterations reached"}
    
    critique_prompt = f"""Evaluate this answer and retrieval for the question.
    
    Question: {query}
    Answer: {answer}
    Retrieved {len(docs)} documents
    Iteration: {iteration}/{config.max_iterations}
    
    Assess:
    1. Is the answer accurate and complete?
    2. Are the retrieved documents relevant?
    3. Is more retrieval needed? If so, what specific information is missing?
    
    Respond with:
    - SATISFIED: Answer is good, stop
    - NEED_MORE: Need more retrieval (specify what)
    - REVISE: Answer needs revision (specify how)"""
    
    response = llm.invoke([
        SystemMessage(content="You are a critic evaluating RAG outputs for quality."),
        HumanMessage(content=critique_prompt)
    ])
    
    critique = response.content.strip()
    print(f"[Critique] {critique[:100]}...")
    
    needs_more = "NEED_MORE" in critique.upper()
    
    # Extract sub-questions if multi-hop
    sub_questions = state.get("sub_questions", [])
    if "NEED_MORE" in critique.upper() and config.enable_multi_hop:
        # Generate follow-up questions
        followup_prompt = f"""Based on this critique, generate 1-2 specific follow-up questions to retrieve missing information.
        
        Original Question: {query}
        Critique: {critique}
        
        Follow-up Questions (one per line):"""
        
        f_response = llm.invoke([
            SystemMessage(content="Generate specific follow-up questions for retrieval."),
            HumanMessage(content=followup_prompt)
        ])
        
        new_questions = [q.strip() for q in f_response.content.strip().split('\n') if q.strip()][:2]
        sub_questions.extend(new_questions)
    
    return {
        "critique": critique,
        "needs_more_retrieval": needs_more,
        "sub_questions": sub_questions,
        "current_sub_question": state.get("current_sub_question", 0) + (1 if needs_more else 0),
    }


def tool_node(state: AgenticRAGState, config: AgenticRAGConfig, llm) -> Dict[str, Any]:
    """Execute tools if needed"""
    
    if not config.enable_tools:
        return {}
    
    query = state["query"]
    answer = state.get("final_answer", "")
    
    # Check if tools needed
    tool_prompt = f"""Does this question/answer need tool use (calculator, search)?
    
    Question: {query}
    Current Answer: {answer}
    
    If yes, specify tool and input. Format: TOOL_NAME: input
    If no, respond: NONE"""
    
    response = llm.invoke([
        SystemMessage(content="Decide if tools are needed."),
        HumanMessage(content=tool_prompt)
    ])
    
    decision = response.content.strip()
    print(f"[Tool Decision] {decision}")
    
    if "CALCULATOR" in decision.upper():
        # Extract expression
        import re
        match = re.search(r'calculator[:\s]+(.+)', decision, re.IGNORECASE)
        if match:
            expr = match.group(1).strip()
            result = calculator_tool.invoke({"expression": expr})
            return {"final_answer": f"{answer}\n\nCalculation: {expr} = {result}"}
    
    elif "WEB_SEARCH" in decision.upper() or "SEARCH" in decision.upper():
        match = re.search(r'(?:web_)?search[:\s]+(.+)', decision, re.IGNORECASE)
        if match:
            search_q = match.group(1).strip()
            result = web_search_tool.invoke({"query": search_q})
            return {"final_answer": f"{answer}\n\nSearch Result: {result}"}
    
    return {}


# ===========================================
# Main Agentic RAG Class
# ===========================================

class AgenticRAG:
    """Main Agentic RAG system"""
    
    def __init__(self, config: AgenticRAGConfig, documents: List[Document]):
        self.config = config
        self.documents = documents
        
        # Initialize providers
        self.embeddings = EmbeddingFactory.create(config.embedding_provider, config.embedding_model)
        self.llm = LLMFactory.create(config.llm_provider, config.chat_model,
                                     temperature=config.temperature,
                                     max_tokens=config.max_tokens)
        
        # Setup vector store
        self._setup_vector_store()
        
        # Initialize re-ranker
        self.reranker = None
        if SENTENCE_TRANSFORMERS_AVAILABLE:
            try:
                self.reranker = CrossEncoderReranker(top_k=config.top_k_rerank)
            except Exception as e:
                print(f"[Warning] Could not load reranker: {e}")
        
        # Build LangGraph workflow
        if LANGGRAPH_AVAILABLE:
            self.workflow = self._build_workflow()
        else:
            self.workflow = None
            print("[Warning] LangGraph not available, using simple pipeline")
    
    def _setup_vector_store(self):
        """Setup ChromaDB with documents"""
        self.client = chromadb.Client()
        self.collection = self.client.get_or_create_collection(name="agentic_rag_demo")
        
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
        
        print(f"[Vector Store] Indexed {len(texts)} documents")
    
    def _build_workflow(self):
        """Build LangGraph workflow"""
        
        workflow = StateGraph(AgenticRAGState)
        
        # Add nodes
        workflow.add_node("router", lambda s: router_node(s, self.config, self.llm))
        workflow.add_node("retrieve", lambda s: retrieval_node(s, self.config, self.collection, 
                                                                self.embeddings, self.llm, 
                                                                self.documents, self.documents, 
                                                                self.reranker))
        workflow.add_node("generate", lambda s: generate_node(s, self.llm))
        workflow.add_node("critique", lambda s: critique_node(s, self.config, self.llm))
        workflow.add_node("tools", lambda s: tool_node(s, self.config, self.llm))
        
        # Define edges
        workflow.set_entry_point("router")
        
        def route_decision(state):
            strategy = state.get("current_strategy", "retrieve")
            if strategy == "direct":
                return "generate"
            elif strategy == "tools":
                return "tools"
            else:
                return "retrieve"
        
        workflow.add_conditional_edges("router", route_decision, {
            "generate": "generate",
            "retrieve": "retrieve",
            "tools": "tools",
        })
        
        workflow.add_edge("retrieve", "generate")
        workflow.add_edge("tools", "generate")
        workflow.add_edge("generate", "critique")
        
        def critique_decision(state):
            if state.get("needs_more_retrieval", False):
                return "retrieve"
            return "end"
        
        workflow.add_conditional_edges("critique", critique_decision, {
            "retrieve": "retrieve",
            "end": END,
        })
        
        # Compile with memory
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)
    
    def invoke(self, query: str, thread_id: str = "default") -> str:
        """Run the agentic RAG pipeline"""
        
        initial_state = {
            "messages": [HumanMessage(content=query)],
            "query": query,
            "retrieved_docs": [],
            "retrieval_history": [],
            "current_strategy": "",
            "iteration": 0,
            "critique": "",
            "needs_more_retrieval": False,
            "final_answer": "",
            "sub_questions": [],
            "current_sub_question": 0,
        }
        
        if self.workflow:
            config = {"configurable": {"thread_id": thread_id}}
            result = self.workflow.invoke(initial_state, config)
            return result.get("final_answer", "No answer generated")
        else:
            # Fallback simple pipeline
            return self._simple_pipeline(query)
    
    def _simple_pipeline(self, query: str) -> str:
        """Simple pipeline without LangGraph"""
        
        # Retrieve
        retriever = DenseRetrieval(self.config, self.collection, self.embeddings)
        docs = retriever.retrieve(query, self.config.top_k_retrieval)
        
        if self.reranker and docs:
            docs = self.reranker.rerank(query, docs, self.config.top_k_rerank)
        
        # Generate
        context = "\n\n".join([f"[Doc {i+1}] {doc.page_content}" for i, doc in enumerate(docs)])
        
        gen_prompt = f"""Answer using context. Cite sources as [Doc N].
        
        Context:
        {context}
        
        Question: {query}
        
        Answer:"""
        
        response = self.llm.invoke([
            SystemMessage(content="Answer using retrieved context."),
            HumanMessage(content=gen_prompt)
        ])
        
        return response.content


# ===========================================
# Demo Documents
# ===========================================

def load_demo_documents() -> List[Document]:
    """Load demonstration documents"""
    return [
        Document(
            page_content="""Retrieval-Augmented Generation (RAG) combines information retrieval with generative AI.
            The basic pipeline: 1) Chunk documents, 2) Create embeddings, 3) Store in vector DB, 
            4) Retrieve relevant chunks for query, 5) Generate answer with context.
            Introduced by Lewis et al. (2020) at Meta AI. Key benefit: grounds LLM responses in factual data.""",
            metadata={"source": "rag_intro", "topic": "basics"}
        ),
        Document(
            page_content="""HyDE (Hypothetical Document Embeddings) generates a hypothetical answer first, 
            then embeds it for retrieval. This bridges the semantic gap between short queries and long documents.
            Paper: Gao et al., 2022. Zero-shot, no relevance labels needed. Effective for technical queries.""",
            metadata={"source": "hyde", "topic": "advanced"}
        ),
        Document(
            page_content="""Cross-encoder re-ranking processes query and document together with full attention.
            Models: cross-encoder/ms-marco-MiniLM-L-6-v2, BAAI/bge-reranker-base/large.
            Two-stage: fast bi-encoder retrieval (top-50), then cross-encoder re-rank (top-5).
            Significantly improves precision over bi-encoder alone.""",
            metadata={"source": "rerank", "topic": "advanced"}
        ),
        Document(
            page_content="""Agentic RAG gives LLMs agency over retrieval: decides when to retrieve, 
            which strategy to use, iterates based on findings, combines with tools.
            Patterns: Router, Iterative, Multi-hop, Self-correcting (Self-RAG).
            Self-RAG (Asai et al., 2023): generates retrieval tokens, critiques own output.""",
            metadata={"source": "agentic_rag", "topic": "agentic"}
        ),
        Document(
            page_content="""LangGraph for Agentic RAG: stateful workflows, conditional edges, 
            human-in-the-loop, persistence, observability. Key concepts: StateGraph, nodes, edges, checkpointers.
            Production-ready with LangSmith tracing. Better than simple chains for complex workflows.""",
            metadata={"source": "langgraph", "topic": "framework"}
        ),
        Document(
            page_content="""Andrej Karpathy's resources: "Zero to Hero" (nn-zero-to-hero) teaches neural nets from scratch.
            "llm.c" trains GPT-2 in C/CUDA. "State of GPT" talk covers LLM training fundamentals.
            Essential for understanding transformer architecture, attention, backprop, training dynamics.""",
            metadata={"source": "karpathy", "topic": "education"}
        ),
        Document(
            page_content="""Vector databases comparison: ChromaDB (easy, local), FAISS (fast, memory), 
            Pinecone (managed, scale), Weaviate (GraphQL, hybrid), Qdrant (Rust, performance).
            For dev: ChromaDB/FAISS. For production: Pinecone/Weaviate/Qdrant.
            Key features: filtering, hybrid search, persistence, multi-tenancy.""",
            metadata={"source": "vectordb", "topic": "infrastructure"}
        ),
        Document(
            page_content="""RAG Evaluation with RAGAS: Faithfulness (factual consistency), 
            Answer Relevancy, Context Precision, Context Recall, Context Relevancy.
            Uses LLM-as-judge. No human annotations needed. Integrates with LangChain/LlamaIndex.""",
            metadata={"source": "ragas", "topic": "evaluation"}
        ),
    ]


# ===========================================
# Demo
# ===========================================

def run_demo():
    """Run Agentic RAG demonstration"""
    print("🚀 Starting Agentic RAG Demo")
    print("=" * 60)
    
    # Load documents
    documents = load_demo_documents()
    print(f"Loaded {len(documents)} documents")
    
    # Configuration
    config = AgenticRAGConfig(
        llm_provider=LLMProvider.GEMINI,
        chat_model="gemini-2.0-flash-exp",
        embedding_provider=LLMProvider.GEMINI,
        embedding_model="models/gemini-embedding-001",
        temperature=0.3,
        max_tokens=4096,
        max_iterations=5,
        top_k_retrieval=8,
        top_k_rerank=4,
        enable_self_correction=True,
        enable_multi_hop=True,
        enable_tools=True,
    )
    
    # Initialize system
    rag = AgenticRAG(config, documents)
    
    # Test queries
    test_queries = [
        "What is HyDE and how does it work?",  # Simple retrieval
        "Compare dense retrieval with HyDE for technical queries",  # Comparative
        "Explain how Agentic RAG differs from standard RAG and give an example",  # Multi-hop
        "Calculate the top_k_retrieval divided by top_k_rerank from the config",  # Tool use
        "What vector database would you recommend for a production RAG system with 10M documents?",  # Complex reasoning
    ]
    
    for query in test_queries:
        print(f"\n{'─'*60}")
        print(f"QUERY: {query}")
        print(f"{'─'*60}")
        
        start_time = time.time()
        answer = rag.invoke(query)
        elapsed = time.time() - start_time
        
        print(f"\nANSWER ({elapsed:.2f}s):")
        print(answer)
    
    print(f"\n{'='*60}")
    print("Demo complete!")


if __name__ == "__main__":
    run_demo()