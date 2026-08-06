"""
Tutorial 4: Agentic AI Fundamentals

This module implements core agentic AI concepts:
1. Tool Use & Function Calling
2. Planning & Reasoning (ReAct, Plan-and-Execute, Chain-of-Thought)
3. Memory Systems (Short-term, Long-term, Episodic, Semantic, Working)
4. Agent Frameworks (LangGraph implementation)
5. Evaluation & Observability

References:
- ReAct: Yao et al., 2022 - https://arxiv.org/abs/2210.03629
- Chain-of-Thought: Wei et al., 2022 - https://arxiv.org/abs/2201.11903
- Tree-of-Thoughts: Yao et al., 2023 - https://arxiv.org/abs/2305.10601
- Generative Agents: Park et al., 2023 - https://arxiv.org/abs/2304.03442
- LangGraph: https://langchain-ai.github.io/langgraph/
"""

import os
import json
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional, Literal, Annotated, Sequence, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

from dotenv import load_dotenv
load_dotenv()

# LangChain & LangGraph imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableConfig
from langchain_core.output_parsers import PydanticToolsParser
from pydantic import BaseModel, Field

# Provider imports
try:
    from langchain_openai import ChatOpenAI
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

try:
    from langchain_anthropic import ChatAnthropic
    ANTHROPIC_AVAILABLE = True
except ImportError:
    ANTHROPIC_AVAILABLE = False

try:
    from langchain_google_genai import ChatGoogleGenerativeAI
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

# Memory
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings


# ===========================================
# Configuration & Data Classes
# ===========================================

class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"

class AgentType(str, Enum):
    REACT = "react"
    PLAN_AND_EXECUTE = "plan_and_execute"
    CHAIN_OF_THOUGHT = "cot"
    TREE_OF_THOUGHTS = "tot"

@dataclass
class AgentConfig:
    """Configuration for agent"""
    llm_provider: LLMProvider = LLMProvider.GEMINI
    chat_model: str = "gemini-2.0-flash-exp"
    agent_type: AgentType = AgentType.REACT
    temperature: float = 0.7
    max_tokens: int = 4096
    max_iterations: int = 10
    enable_memory: bool = True
    memory_type: str = "vector"  # "buffer", "vector", "episodic"
    system_prompt: str = ""

@dataclass
class ToolResult:
    """Result from tool execution"""
    tool_name: str
    success: bool
    result: Any
    error: str = ""
    execution_time: float = 0.0


# ===========================================
# Tool Definitions
# ===========================================

class CalculatorInput(BaseModel):
    expression: str = Field(description="Mathematical expression to evaluate")

@tool("calculator", args_schema=CalculatorInput, return_direct=False)
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression safely."""
    import math
    import re
    
    # Safety: only allow basic math operations
    allowed_chars = set("0123456789+-*/().% ")
    if not all(c in allowed_chars for c in expression):
        return "Error: Invalid characters in expression"
    
    try:
        # Use eval with restricted globals
        result = eval(expression, {"__builtins__": {}}, {k: getattr(math, k) for k in dir(math) if not k.startswith("_")})
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"


class SearchInput(BaseModel):
    query: str = Field(description="Search query")
    max_results: int = Field(default=5, description="Maximum number of results")

@tool("web_search", args_schema=SearchInput, return_direct=False)
def web_search(query: str, max_results: int = 5) -> str:
    """Search the web for information. (Mock implementation - replace with real search API)"""
    # In production, integrate with SerpAPI, Tavily, or similar
    return f"[Mock Search] Results for '{query}':\n1. Result 1 about {query}\n2. Result 2 about {query}\n3. Result 3 about {query}"


class CodeExecutionInput(BaseModel):
    code: str = Field(description="Python code to execute")
    timeout: int = Field(default=10, description="Timeout in seconds")

@tool("python_repl", args_schema=CodeExecutionInput, return_direct=False)
def python_repl(code: str, timeout: int = 10) -> str:
    """Execute Python code in a sandboxed environment. (Mock - use proper sandbox in production)"""
    # WARNING: This is a mock. In production, use a proper sandbox like E2B, Modal, or Docker
    return f"[Mock Python REPL] Executed:\n{code}\n\nOutput: <result would appear here>"


class FileReadInput(BaseModel):
    path: str = Field(description="File path to read")

@tool("file_read", args_schema=FileReadInput, return_direct=False)
def file_read(path: str) -> str:
    """Read a file from the local filesystem."""
    try:
        with open(path, 'r') as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {str(e)}"


class FileWriteInput(BaseModel):
    path: str = Field(description="File path to write")
    content: str = Field(description="Content to write")

@tool("file_write", args_schema=FileWriteInput, return_direct=False)
def file_write(path: str, content: str) -> str:
    """Write content to a file."""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w') as f:
            f.write(content)
        return f"Successfully wrote to {path}"
    except Exception as e:
        return f"Error writing file: {str(e)}"


# Tool registry
AVAILABLE_TOOLS = {
    "calculator": calculator,
    "web_search": web_search,
    "python_repl": python_repl,
    "file_read": file_read,
    "file_write": file_write,
}


# ===========================================
# LLM Provider Factory
# ===========================================

class LLMProviderFactory:
    @staticmethod
    def create(provider: LLMProvider, model: str, **kwargs):
        if provider == LLMProvider.OPENAI:
            if not OPENAI_AVAILABLE:
                raise ValueError("OpenAI not installed")
            return ChatOpenAI(
                model=model or "gpt-4o-mini",
                api_key=os.getenv("OPENAI_API_KEY"),
                temperature=kwargs.get("temperature", 0.7),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.ANTHROPIC:
            if not ANTHROPIC_AVAILABLE:
                raise ValueError("Anthropic not installed")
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
            raise ValueError(f"Unknown provider: {provider}")


# ===========================================
# Memory Systems
# ===========================================

class BaseMemory(ABC):
    """Abstract base class for memory systems"""
    
    @abstractmethod
    def add(self, messages: List[BaseMessage]) -> None:
        pass
    
    @abstractmethod
    def get(self, query: str = "") -> List[BaseMessage]:
        pass
    
    @abstractmethod
    def clear(self) -> None:
        pass


class ConversationBufferMemory(BaseMemory):
    """Simple conversation buffer memory (short-term)"""
    
    def __init__(self, max_messages: int = 20):
        self.messages: List[BaseMessage] = []
        self.max_messages = max_messages
    
    def add(self, messages: List[BaseMessage]) -> None:
        self.messages.extend(messages)
        # Keep only last max_messages
        if len(self.messages) > self.max_messages:
            self.messages = self.messages[-self.max_messages:]
    
    def get(self, query: str = "") -> List[BaseMessage]:
        return self.messages
    
    def clear(self) -> None:
        self.messages = []


class VectorStoreMemory(BaseMemory):
    """Long-term memory using vector store for semantic retrieval"""
    
    def __init__(self, embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
        self.vectorstore = None
        self.messages: List[BaseMessage] = []
    
    def add(self, messages: List[BaseMessage]) -> None:
        self.messages.extend(messages)
        
        # Convert messages to documents for vector store
        texts = []
        metadatas = []
        for i, msg in enumerate(messages):
            texts.append(f"{msg.type}: {msg.content}")
            metadatas.append({"type": msg.type, "index": len(self.messages) - len(messages) + i})
        
        if self.vectorstore is None:
            self.vectorstore = FAISS.from_texts(texts, self.embeddings, metadatas=metadatas)
        else:
            self.vectorstore.add_texts(texts, metadatas=metadatas)
    
    def get(self, query: str = "", k: int = 5) -> List[BaseMessage]:
        if self.vectorstore is None or not query:
            return self.messages[-10:]  # Return recent if no query
        
        docs = self.vectorstore.similarity_search(query, k=k)
        # Convert back to messages (simplified)
        retrieved = []
        for doc in docs:
            msg_type = doc.metadata.get("type", "human")
            if msg_type == "human":
                retrieved.append(HumanMessage(content=doc.page_content))
            else:
                retrieved.append(AIMessage(content=doc.page_content))
        return retrieved
    
    def clear(self) -> None:
        self.messages = []
        self.vectorstore = None


class EpisodicMemory(BaseMemory):
    """Episodic memory for specific events/experiences"""
    
    def __init__(self):
        self.episodes: List[Dict[str, Any]] = []
    
    def add_episode(self, event: str, context: Dict[str, Any], outcome: str = "") -> None:
        episode = {
            "timestamp": datetime.now().isoformat(),
            "event": event,
            "context": context,
            "outcome": outcome,
        }
        self.episodes.append(episode)
    
    def add(self, messages: List[BaseMessage]) -> None:
        # Extract episodes from messages (simplified)
        for msg in messages:
            if msg.type == "ai" and hasattr(msg, 'tool_calls') and msg.tool_calls:
                self.add_episode(
                    event=f"Tool use: {[tc['name'] for tc in msg.tool_calls]}",
                    context={"message": msg.content},
                )
    
    def get(self, query: str = "") -> List[BaseMessage]:
        # Return recent episodes as messages
        recent = self.episodes[-5:]
        messages = []
        for ep in recent:
            content = f"[Episode] {ep['event']} at {ep['timestamp']}: {ep['context']}"
            messages.append(AIMessage(content=content))
        return messages
    
    def clear(self) -> None:
        self.episodes = []


class WorkingMemory:
    """Working memory (scratchpad) for task execution"""
    
    def __init__(self):
        self.scratchpad: Dict[str, Any] = {}
        self.plan: List[str] = []
        self.current_step: int = 0
        self.variables: Dict[str, Any] = {}
    
    def set(self, key: str, value: Any) -> None:
        self.scratchpad[key] = value
    
    def get(self, key: str, default: Any = None) -> Any:
        return self.scratchpad.get(key, default)
    
    def update_plan(self, plan: List[str]) -> None:
        self.plan = plan
        self.current_step = 0
    
    def next_step(self) -> Optional[str]:
        if self.current_step < len(self.plan):
            step = self.plan[self.current_step]
            self.current_step += 1
            return step
        return None
    
    def set_variable(self, name: str, value: Any) -> None:
        self.variables[name] = value
    
    def get_variable(self, name: str, default: Any = None) -> Any:
        return self.variables.get(name, default)
    
    def clear(self) -> None:
        self.scratchpad = {}
        self.plan = []
        self.current_step = 0
        self.variables = {}


class MemoryManager:
    """Manages multiple memory systems"""
    
    def __init__(self, memory_type: str = "vector"):
        self.short_term = ConversationBufferMemory()
        self.long_term = VectorStoreMemory() if memory_type == "vector" else None
        self.episodic = EpisodicMemory()
        self.working = WorkingMemory()
        self.memory_type = memory_type
    
    def add_interaction(self, messages: List[BaseMessage]) -> None:
        self.short_term.add(messages)
        if self.long_term:
            self.long_term.add(messages)
        self.episodic.add(messages)
    
    def get_context(self, query: str = "") -> List[BaseMessage]:
        context = []
        context.extend(self.short_term.get())
        if self.long_term and query:
            context.extend(self.long_term.get(query))
        context.extend(self.episodic.get(query))
        return context
    
    def clear_all(self) -> None:
        self.short_term.clear()
        if self.long_term:
            self.long_term.clear()
        self.episodic.clear()
        self.working.clear()


# ===========================================
# Agent State (for LangGraph)
# ===========================================

class AgentState(BaseModel):
    """State for LangGraph agent"""
    messages: Annotated[Sequence[BaseMessage], "The conversation messages"] = []
    working_memory: Dict[str, Any] = Field(default_factory=dict)
    plan: List[str] = Field(default_factory=list)
    current_step: int = 0
    iterations: int = 0
    final_answer: str = ""


# ===========================================
# ReAct Agent Implementation
# ===========================================

class ReActAgent:
    """
    ReAct (Reasoning + Acting) Agent
    
    Based on: Yao et al., 2022 - https://arxiv.org/abs/2210.03629
    
    Pattern:
    Thought: Reason about what to do
    Action: Execute a tool
    Observation: See the result
    ... repeat until done
    Finish: Provide final answer
    """
    
    def __init__(self, config: AgentConfig, tools: Dict[str, BaseTool] = None):
        self.config = config
        self.tools = tools or AVAILABLE_TOOLS
        self.llm = LLMProviderFactory.create(config.llm_provider, config.chat_model,
                                             temperature=config.temperature,
                                             max_tokens=config.max_tokens)
        self.memory = MemoryManager(config.memory_type) if config.enable_memory else None
        self.system_prompt = config.system_prompt or self._default_system_prompt()
        
        # Bind tools to LLM
        self.llm_with_tools = self.llm.bind_tools(list(self.tools.values()))
    
    def _default_system_prompt(self) -> str:
        return """You are an AI assistant that uses the ReAct pattern (Reasoning + Acting) to solve tasks.

You have access to the following tools:
{tools}

Follow this format:
Thought: Your reasoning about what to do next
Action: The tool to use (must be one of: {tool_names})
Action Input: The input to the tool
Observation: The result of the tool
... (repeat Thought/Action/Observation as needed)
Thought: I have enough information to answer
Final Answer: Your final response to the user

IMPORTANT: 
- Always think step by step
- Use tools when you need information or computation
- Be concise but thorough
- If a tool fails, try a different approach"""
    
    def _format_tools(self) -> str:
        tool_descs = []
        for name, tool in self.tools.items():
            tool_descs.append(f"- {name}: {tool.description}")
        return "\n".join(tool_descs)
    
    def _format_tool_names(self) -> str:
        return ", ".join(self.tools.keys())
    
    def invoke(self, query: str, config: RunnableConfig = None) -> str:
        """Run the agent on a query"""
        messages = [
            SystemMessage(content=self.system_prompt.format(
                tools=self._format_tools(),
                tool_names=self._format_tool_names()
            )),
            HumanMessage(content=query)
        ]
        
        iterations = 0
        max_iterations = self.config.max_iterations
        
        while iterations < max_iterations:
            # Get LLM response
            response = self.llm_with_tools.invoke(messages)
            messages.append(response)
            
            # Check for tool calls
            if response.tool_calls:
                for tool_call in response.tool_calls:
                    tool_name = tool_call["name"]
                    tool_args = tool_call["args"]
                    tool_id = tool_call["id"]
                    
                    if tool_name in self.tools:
                        tool = self.tools[tool_name]
                        try:
                            result = tool.invoke(tool_args)
                        except Exception as e:
                            result = f"Error: {str(e)}"
                    else:
                        result = f"Error: Unknown tool {tool_name}"
                    
                    messages.append(ToolMessage(content=str(result), tool_call_id=tool_id))
            
            else:
                # No tool calls - check if final answer
                if "Final Answer:" in response.content:
                    final_answer = response.content.split("Final Answer:")[-1].strip()
                    if self.memory:
                        self.memory.add_interaction(messages)
                    return final_answer
                # Continue reasoning
                iterations += 1
        
        return "Max iterations reached. Could not complete task."


# ===========================================
# Plan-and-Execute Agent
# ===========================================

class PlanAndExecuteAgent:
    """
    Plan-and-Execute Agent
    
    Separates planning from execution:
    1. Planner creates a step-by-step plan
    2. Executor executes each step, can re-plan
    
    Reference: LangGraph Plan-and-Execute - https://langchain-ai.github.io/langgraph/how-tos/plan-and-execute/
    """
    
    def __init__(self, config: AgentConfig, tools: Dict[str, BaseTool] = None):
        self.config = config
        self.tools = tools or AVAILABLE_TOOLS
        self.llm = LLMProviderFactory.create(config.llm_provider, config.chat_model,
                                             temperature=config.temperature,
                                             max_tokens=config.max_tokens)
        self.memory = MemoryManager(config.memory_type) if config.enable_memory else None
    
    def _create_planner(self):
        planner_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are a planner. Create a step-by-step plan to accomplish the user's task.
            You have access to these tools: {tool_names}
            
            Return a JSON array of steps, each with:
            - "step": description of the step
            - "tool": tool to use (or "reasoning" for thinking steps)
            - "input": input for the tool (or question for reasoning)"""),
            ("human", "{task}")
        ])
        return planner_prompt | self.llm
    
    def _create_executor(self):
        executor_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an executor. Execute a single step of the plan.
            You have access to these tools: {tool_names}
            
            Current step: {step}
            Previous results: {previous_results}
            
            Execute the step and return the result."""),
            ("human", "{step_input}")
        ])
        return executor_prompt | self.llm.bind_tools(list(self.tools.values()))
    
    def invoke(self, query: str) -> str:
        # This is a simplified implementation
        # Full implementation would use LangGraph for proper state management
        
        # Step 1: Create plan
        planner = self._create_planner()
        tool_names = ", ".join(self.tools.keys())
        
        plan_response = planner.invoke({"task": query, "tool_names": tool_names})
        
        # Parse plan (simplified)
        plan_text = plan_response.content
        print(f"[Plan] {plan_text}")
        
        # Step 2: Execute plan (simplified - just run ReAct for now)
        react_agent = ReActAgent(self.config, self.tools)
        return react_agent.invoke(query)


# ===========================================
# Chain-of-Thought Agent
# ===========================================

class CoTAgent:
    """
    Chain-of-Thought Agent
    
    Forces the model to reason step-by-step before answering.
    
    Reference: Wei et al., 2022 - https://arxiv.org/abs/2201.11903
    """
    
    def __init__(self, config: AgentConfig, tools: Dict[str, BaseTool] = None):
        self.config = config
        self.tools = tools or AVAILABLE_TOOLS
        self.llm = LLMProviderFactory.create(config.llm_provider, config.chat_model,
                                             temperature=config.temperature,
                                             max_tokens=config.max_tokens)
        self.memory = MemoryManager(config.memory_type) if config.enable_memory else None
    
    def invoke(self, query: str) -> str:
        cot_prompt = f"""Think step by step to solve this problem.

Question: {query}

Let's think step by step:

1. First, I need to understand what is being asked
2. Then, I'll break it down into smaller parts
3. For each part, I'll determine if I need to use a tool
4. Finally, I'll synthesize the answer

Step-by-step reasoning:"""
        
        messages = [
            SystemMessage(content="You are a helpful assistant that thinks step by step."),
            HumanMessage(content=cot_prompt)
        ]
        
        response = self.llm.invoke(messages)
        
        # Extract final answer after reasoning
        if "Final Answer:" in response.content:
            return response.content.split("Final Answer:")[-1].strip()
        
        return response.content


# ===========================================
# LangGraph Agent (Production-Ready)
# ===========================================

def create_langgraph_agent(config: AgentConfig, tools: Dict[str, BaseTool] = None):
    """
    Create a production-ready LangGraph agent with proper state management.
    
    This is the recommended approach for production systems.
    """
    if not LANGGRAPH_AVAILABLE:
        raise ValueError("LangGraph not installed. Run: pip install langgraph")
    
    tools_list = list((tools or AVAILABLE_TOOLS).values())
    llm = LLMProviderFactory.create(config.llm_provider, config.chat_model,
                                    temperature=config.temperature,
                                    max_tokens=config.max_tokens)
    llm_with_tools = llm.bind_tools(tools_list)
    
    # System prompt
    tool_descs = "\n".join([f"- {t.name}: {t.description}" for t in tools_list])
    tool_names = ", ".join([t.name for t in tools_list])
    
    system_prompt = f"""You are an AI assistant using tools to solve tasks.

Available tools:
{tool_descs}

Use the ReAct pattern:
Thought: Reason about what to do
Action: Use a tool ({tool_names})
Observation: See result
... repeat until done
Final Answer: Provide answer"""
    
    def agent_node(state: AgentState):
        messages = state.messages
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=system_prompt)] + list(messages)
        
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}
    
    def should_continue(state: AgentState):
        last_message = state.messages[-1]
        if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
            return "tools"
        return "end"
    
    # Build graph
    workflow = StateGraph(AgentState)
    workflow.add_node("agent", agent_node)
    workflow.add_node("tools", ToolNode(tools_list))
    
    workflow.set_entry_point("agent")
    workflow.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
    workflow.add_edge("tools", "agent")
    
    # Compile with memory
    memory = MemorySaver()
    app = workflow.compile(checkpointer=memory)
    
    return app


# ===========================================
# Agent Factory
# ===========================================

class AgentFactory:
    """Factory for creating different agent types"""
    
    @staticmethod
    def create(config: AgentConfig, tools: Dict[str, BaseTool] = None):
        if config.agent_type == AgentType.REACT:
            return ReActAgent(config, tools)
        elif config.agent_type == AgentType.PLAN_AND_EXECUTE:
            return PlanAndExecuteAgent(config, tools)
        elif config.agent_type == AgentType.CHAIN_OF_THOUGHT:
            return CoTAgent(config, tools)
        elif config.agent_type == AgentType.TREE_OF_THOUGHTS:
            # ToT is complex - would need custom implementation
            return ReActAgent(config, tools)  # Fallback
        else:
            raise ValueError(f"Unknown agent type: {config.agent_type}")
    
    @staticmethod
    def create_langgraph(config: AgentConfig, tools: Dict[str, BaseTool] = None):
        return create_langgraph_agent(config, tools)


# ===========================================
# Evaluation & Observability
# ===========================================

@dataclass
class AgentTrajectory:
    """Record of agent execution for evaluation"""
    query: str
    steps: List[Dict[str, Any]]
    final_answer: str
    success: bool
    total_time: float
    tool_calls: int
    iterations: int
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class AgentEvaluator:
    """Evaluate agent performance"""
    
    def __init__(self):
        self.trajectories: List[AgentTrajectory] = []
    
    def record(self, trajectory: AgentTrajectory):
        self.trajectories.append(trajectory)
    
    def get_metrics(self) -> Dict[str, Any]:
        if not self.trajectories:
            return {}
        
        total = len(self.trajectories)
        successful = sum(1 for t in self.trajectories if t.success)
        
        return {
            "total_runs": total,
            "success_rate": successful / total,
            "avg_iterations": sum(t.iterations for t in self.trajectories) / total,
            "avg_tool_calls": sum(t.tool_calls for t in self.trajectories) / total,
            "avg_time": sum(t.total_time for t in self.trajectories) / total,
        }
    
    def export_trajectories(self, path: str):
        with open(path, 'w') as f:
            json.dump([{
                "query": t.query,
                "steps": t.steps,
                "final_answer": t.final_answer,
                "success": t.success,
                "total_time": t.total_time,
                "tool_calls": t.tool_calls,
                "iterations": t.iterations,
                "timestamp": t.timestamp,
            } for t in self.trajectories], f, indent=2)


# ===========================================
# Demo / Main Function
# ===========================================

def run_demo():
    """Run agentic AI demonstration"""
    print("🤖 Starting Agentic AI Demo")
    print("=" * 60)
    
    # Configuration
    config = AgentConfig(
        llm_provider=LLMProvider.GEMINI,
        chat_model="gemini-2.0-flash-exp",
        agent_type=AgentType.REACT,
        temperature=0.7,
        max_tokens=4096,
        max_iterations=10,
        enable_memory=True,
        memory_type="vector",
    )
    
    # Create agent
    agent = AgentFactory.create(config)
    
    # Test queries
    test_queries = [
        "Calculate 15% of 2450 and then add 100 to the result",
        "Search for information about Retrieval-Augmented Generation",
        "Write a Python function to calculate fibonacci numbers and save it to fibonacci.py",
    ]
    
    evaluator = AgentEvaluator()
    
    for query in test_queries:
        print(f"\n{'─'*60}")
        print(f"QUERY: {query}")
        print(f"{'─'*60}")
        
        import time
        start_time = time.time()
        
        try:
            answer = agent.invoke(query)
            elapsed = time.time() - start_time
            
            print(f"\nANSWER:\n{answer}")
            
            # Record trajectory (simplified)
            trajectory = AgentTrajectory(
                query=query,
                steps=[],
                final_answer=answer,
                success=True,
                total_time=elapsed,
                tool_calls=0,  # Would need to track in real implementation
                iterations=0,
            )
            evaluator.record(trajectory)
            
        except Exception as e:
            print(f"Error: {e}")
            trajectory = AgentTrajectory(
                query=query,
                steps=[],
                final_answer=f"Error: {e}",
                success=False,
                total_time=time.time() - start_time,
                tool_calls=0,
                iterations=0,
            )
            evaluator.record(trajectory)
    
    # Print metrics
    print(f"\n{'='*60}")
    print("EVALUATION METRICS:")
    metrics = evaluator.get_metrics()
    for key, value in metrics.items():
        print(f"  {key}: {value}")
    
    # Export trajectories
    evaluator.export_trajectories("agent_trajectories.json")
    print("\nTrajectories exported to agent_trajectories.json")


if __name__ == "__main__":
    run_demo()