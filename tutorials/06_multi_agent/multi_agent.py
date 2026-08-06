"""
Tutorial 6: Multi-Agent Systems

This module implements multi-agent collaboration patterns:
1. Supervisor/Orchestrator Pattern
2. Hierarchical Teams
3. Peer-to-Peer Collaboration
4. Sequential Pipeline
5. Competitive/Debate Pattern
6. LangGraph Implementation (Production-ready)
7. AutoGen & CrewAI Integration Examples

References:
- Generative Agents: Park et al., 2023 - https://arxiv.org/abs/2304.03442
- AutoGen: Wu et al., 2023 - https://arxiv.org/abs/2308.08155
- MetaGPT: Hong et al., 2023 - https://arxiv.org/abs/2308.00352
- LangGraph Multi-Agent: https://langchain-ai.github.io/langgraph/tutorials/multi_agent/
"""

import os
import json
import time
from datetime import datetime
from typing import List, Dict, Any, Optional, Literal, Annotated, Sequence, TypedDict, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod

from dotenv import load_dotenv
load_dotenv()

# LangChain imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool, tool
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableConfig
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


# ===========================================
# Configuration & Data Classes
# ===========================================

class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"

class AgentRole(str, Enum):
    SUPERVISOR = "supervisor"
    PLANNER = "planner"
    RESEARCHER = "researcher"
    CODER = "coder"
    CRITIC = "critic"
    EXECUTOR = "executor"
    SUMMARIZER = "summarizer"

class CoordinationPattern(str, Enum):
    SUPERVISOR = "supervisor"
    HIERARCHICAL = "hierarchical"
    PEER_TO_PEER = "peer_to_peer"
    SEQUENTIAL = "sequential"
    COMPETITIVE = "competitive"

@dataclass
class MultiAgentConfig:
    """Configuration for multi-agent system"""
    llm_provider: LLMProvider = LLMProvider.GEMINI
    chat_model: str = "gemini-2.0-flash-exp"
    coordination_pattern: CoordinationPattern = CoordinationPattern.SUPERVISOR
    temperature: float = 0.7
    max_tokens: int = 4096
    max_iterations: int = 10
    enable_human_in_loop: bool = False
    agents: List[AgentRole] = field(default_factory=lambda: [
        AgentRole.SUPERVISOR, AgentRole.RESEARCHER, AgentRole.CODER, AgentRole.CRITIC
    ])

@dataclass
class AgentMessage:
    """Message between agents"""
    sender: str
    recipient: str  # "all" for broadcast
    content: str
    message_type: str = "message"  # message, task, result, query
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


# ===========================================
# LLM Factory
# ===========================================

class LLMFactory:
    @staticmethod
    def create(provider: LLMProvider, model: str = None, **kwargs):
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
# Base Agent Class
# ===========================================

class BaseAgent(ABC):
    """Base class for all agents"""
    
    def __init__(self, role: AgentRole, config: MultiAgentConfig, llm, name: str = None):
        self.role = role
        self.config = config
        self.llm = llm
        self.name = name or role.value
        self.message_history: List[AgentMessage] = []
    
    @abstractmethod
    def get_system_prompt(self) -> str:
        pass
    
    def receive_message(self, message: AgentMessage) -> None:
        self.message_history.append(message)
    
    def send_message(self, recipient: str, content: str, message_type: str = "message", **metadata) -> AgentMessage:
        msg = AgentMessage(
            sender=self.name,
            recipient=recipient,
            content=content,
            message_type=message_type,
            metadata=metadata
        )
        self.message_history.append(msg)
        return msg
    
    def process(self, input_data: Any) -> Any:
        """Process input and return output"""
        messages = [
            SystemMessage(content=self.get_system_prompt()),
        ]
        
        # Add relevant history
        for msg in self.message_history[-5:]:
            if msg.message_type == "message":
                if msg.sender == self.name:
                    messages.append(AIMessage(content=f"[{self.name}] {msg.content}"))
                else:
                    messages.append(HumanMessage(content=f"[{msg.sender}] {msg.content}"))
        
        # Add current input
        if isinstance(input_data, str):
            messages.append(HumanMessage(content=input_data))
        elif isinstance(input_data, list):
            messages.extend(input_data)
        
        response = self.llm.invoke(messages)
        return response.content


# ===========================================
# Specialized Agents
# ===========================================

class SupervisorAgent(BaseAgent):
    """Orchestrates other agents, decomposes tasks, aggregates results"""
    
    def get_system_prompt(self) -> str:
        return f"""You are a Supervisor Agent coordinating a team of specialists.

Team Members:
- Researcher: Finds information, searches web, retrieves from knowledge base
- Coder: Writes, debugs, tests code
- Critic: Reviews work, finds issues, suggests improvements
- Summarizer: Synthesizes information, creates final output

Your responsibilities:
1. Analyze the user's request and decompose into sub-tasks
2. Assign tasks to appropriate team members
3. Monitor progress and coordinate dependencies
4. Aggregate results and synthesize final answer
5. Handle conflicts and make decisions

Communication Protocol:
- Send TASK messages to assign work
- Receive RESULT messages from team
- Send QUERY messages for clarification
- Broadcast MESSAGE for team coordination

Always think step by step. Be clear and specific in task assignments.
Format task assignments as:
TASK: [agent_name] - [specific task description]
EXPECTED_OUTPUT: [what you expect]"""

    def decompose_task(self, user_request: str) -> List[Dict[str, Any]]:
        """Decompose user request into sub-tasks"""
        prompt = f"""Decompose this request into specific sub-tasks for the team.

Request: {user_request}

Available agents: researcher, coder, critic, summarizer

Return JSON array of tasks:
[
  {{"agent": "researcher", "task": "specific task", "depends_on": []}},
  ...
]"""
        
        response = self.llm.invoke([
            SystemMessage(content=self.get_system_prompt()),
            HumanMessage(content=prompt)
        ])
        
        try:
            import json
            return json.loads(response.content)
        except:
            # Fallback: simple decomposition
            return [
                {"agent": "researcher", "task": f"Research: {user_request}", "depends_on": []},
                {"agent": "coder", "task": f"Implement solution for: {user_request}", "depends_on": ["researcher"]},
                {"agent": "critic", "task": f"Review implementation for: {user_request}", "depends_on": ["coder"]},
                {"agent": "summarizer", "task": f"Create final summary for: {user_request}", "depends_on": ["critic"]},
            ]


class ResearcherAgent(BaseAgent):
    """Finds information, searches, retrieves from knowledge bases"""
    
    def get_system_prompt(self) -> str:
        return """You are a Researcher Agent specialized in finding and synthesizing information.

Capabilities:
- Web search (simulated)
- Knowledge base retrieval
- Fact-checking
- Technical documentation lookup
- Best practices research

Guidelines:
- Be thorough but concise
- Cite sources when possible
- Distinguish facts from opinions
- Flag uncertainties
- Provide actionable findings

Output format:
FINDINGS:
- [Key finding 1 with source]
- [Key finding 2 with source]

SOURCES:
- [Source 1]
- [Source 2]

RECOMMENDATIONS:
- [Actionable recommendation 1]
- [Actionable recommendation 2]"""


class CoderAgent(BaseAgent):
    """Writes, debugs, and tests code"""
    
    def get_system_prompt(self) -> str:
        return """You are a Coder Agent specialized in writing clean, maintainable code.

Capabilities:
- Write code in multiple languages (Python, JavaScript, TypeScript, etc.)
- Debug and fix issues
- Write tests
- Refactor for clarity and performance
- Follow best practices and design patterns

Guidelines:
- Write production-ready code with error handling
- Include type hints and docstrings
- Follow language-specific conventions
- Consider edge cases
- Write tests for critical functionality

Output format:
```python
# Code here
```

EXPLANATION:
- [Brief explanation of approach]

TESTS:
```python
# Test code here
```"""


class CriticAgent(BaseAgent):
    """Reviews work, finds issues, suggests improvements"""
    
    def get_system_prompt(self) -> str:
        return """You are a Critic Agent specialized in evaluating quality and finding issues.

Review Criteria:
- Correctness: Does it solve the problem accurately?
- Completeness: Are all requirements addressed?
- Code Quality: Clean, maintainable, well-documented?
- Security: Any vulnerabilities or bad practices?
- Performance: Efficient algorithms, no obvious bottlenecks?
- Testing: Adequate test coverage?

Guidelines:
- Be constructive, not just critical
- Prioritize issues by severity (Critical > High > Medium > Low)
- Suggest specific improvements
- Acknowledge what's done well

Output format:
SEVERITY: [Critical/High/Medium/Low]
ISSUES:
- [Issue 1 with location and suggestion]
- [Issue 2 with location and suggestion]

STRENGTHS:
- [What was done well]

RECOMMENDATIONS:
- [Specific improvement 1]
- [Specific improvement 2]

APPROVED: [Yes/No - whether work meets standards]"""


class SummarizerAgent(BaseAgent):
    """Synthesizes information and creates final output"""
    
    def get_system_prompt(self) -> str:
        return """You are a Summarizer Agent specialized in synthesizing information into clear outputs.

Capabilities:
- Executive summaries
- Technical documentation
- User-friendly explanations
- Structured reports
- Decision briefs

Guidelines:
- Tailor detail level to audience
- Use clear structure with headings
- Highlight key takeaways
- Include actionable next steps
- Maintain accuracy from source material

Output format:
# [Title]

## Executive Summary
[2-3 sentence overview]

## Key Findings
- [Finding 1]
- [Finding 2]

## Details
[Structured details]

## Recommendations
1. [Action 1]
2. [Action 2]

## Next Steps
- [Step 1]
- [Step 2]"""


# ===========================================
# Agent Registry
# ===========================================

class AgentRegistry:
    """Manages agent instances"""
    
    def __init__(self, config: MultiAgentConfig):
        self.config = config
        self.llm = LLMFactory.create(config.llm_provider, config.chat_model,
                                     temperature=config.temperature,
                                     max_tokens=config.max_tokens)
        self.agents: Dict[str, BaseAgent] = {}
        self._initialize_agents()
    
    def _initialize_agents(self):
        role_map = {
            AgentRole.SUPERVISOR: SupervisorAgent,
            AgentRole.RESEARCHER: ResearcherAgent,
            AgentRole.CODER: CoderAgent,
            AgentRole.CRITIC: CriticAgent,
            AgentRole.SUMMARIZER: SummarizerAgent,
        }
        
        for role in self.config.agents:
            if role in role_map:
                agent_class = role_map[role]
                self.agents[role.value] = agent_class(role, self.config, self.llm)
    
    def get(self, role: str) -> BaseAgent:
        return self.agents.get(role)
    
    def get_all(self) -> Dict[str, BaseAgent]:
        return self.agents


# ===========================================
# Coordination Patterns
# ===========================================

class SupervisorCoordination:
    """Supervisor/Orchestrator pattern"""
    
    def __init__(self, registry: AgentRegistry):
        self.registry = registry
        self.supervisor = registry.get("supervisor")
        self.results: Dict[str, Any] = {}
    
    def execute(self, user_request: str) -> str:
        print(f"[Supervisor] Starting coordination for: {user_request}")
        
        # Decompose task
        tasks = self.supervisor.decompose_task(user_request)
        print(f"[Supervisor] Decomposed into {len(tasks)} tasks")
        
        # Execute tasks in dependency order
        completed = set()
        
        while len(completed) < len(tasks):
            for task in tasks:
                agent_name = task["agent"]
                depends_on = task.get("depends_on", [])
                
                if agent_name in completed:
                    continue
                
                if all(dep in completed for dep in depends_on):
                    print(f"[Supervisor] Assigning to {agent_name}: {task['task']}")
                    
                    agent = self.registry.get(agent_name)
                    if agent:
                        # Prepare input with dependency results
                        input_data = task["task"]
                        if depends_on:
                            dep_results = "\n\n".join([
                                f"--- {dep} RESULT ---\n{self.results.get(dep, '')}"
                                for dep in depends_on
                            ])
                            input_data = f"{task['task']}\n\nDependency Results:\n{dep_results}"
                        
                        result = agent.process(input_data)
                        self.results[agent_name] = result
                        completed.add(agent_name)
                        print(f"[Supervisor] {agent_name} completed")
        
        # Final synthesis
        final_input = f"Original Request: {user_request}\n\nTeam Results:\n"
        for agent_name, result in self.results.items():
            final_input += f"\n--- {agent_name.upper()} ---\n{result}\n"
        
        final_result = self.supervisor.process(final_input)
        return final_result


class SequentialCoordination:
    """Sequential pipeline pattern"""
    
    def __init__(self, registry: AgentRegistry, pipeline: List[str] = None):
        self.registry = registry
        self.pipeline = pipeline or ["researcher", "coder", "critic", "summarizer"]
    
    def execute(self, user_request: str) -> str:
        print(f"[Sequential] Starting pipeline: {self.pipeline}")
        
        current_input = user_request
        
        for i, agent_name in enumerate(self.pipeline):
            agent = self.registry.get(agent_name)
            if not agent:
                continue
            
            print(f"[Sequential] Step {i+1}/{len(self.pipeline)}: {agent_name}")
            result = agent.process(current_input)
            
            # Pass result to next agent
            current_input = f"Previous step ({agent_name}) output:\n{result}\n\nContinue with your role."
        
        return current_input


class CompetitiveCoordination:
    """Competitive/Debate pattern"""
    
    def __init__(self, registry: AgentRegistry):
        self.registry = registry
    
    def execute(self, user_request: str, positions: List[str] = None) -> str:
        positions = positions or ["pro", "con"]
        
        print(f"[Competitive] Starting debate on: {user_request}")
        
        arguments = {}
        
        for position in positions:
            # Create a temporary critic with specific stance
            critic = self.registry.get("critic")
            if critic:
                prompt = f"""Argue {position.upper()} for this topic:
                
Topic: {user_request}

Provide your best arguments, evidence, and reasoning."""
                
                result = critic.process(prompt)
                arguments[position] = result
                print(f"[Competitive] {position} argument complete")
        
        # Judge/Synthesis
        supervisor = self.registry.get("supervisor")
        if supervisor:
            judge_prompt = f"""Synthesize these arguments into a balanced conclusion:
            
Topic: {user_request}

Arguments:
"""
            for pos, arg in arguments.items():
                judge_prompt += f"\n--- {pos.upper()} ---\n{arg}\n"
            
            judge_prompt += """
Provide:
1. Summary of key points from each side
2. Areas of agreement
3. Areas of disagreement
4. Balanced conclusion
5. Recommendation"""
            
            return supervisor.process(judge_prompt)
        
        return str(arguments)


class PeerToPeerCoordination:
    """Peer-to-peer collaborative pattern"""
    
    def __init__(self, registry: AgentRegistry, max_rounds: int = 3):
        self.registry = registry
        self.max_rounds = max_rounds
    
    def execute(self, user_request: str) -> str:
        print(f"[Peer-to-Peer] Starting collaboration on: {user_request}")
        
        # Initialize shared context
        shared_context = f"Task: {user_request}\n\n"
        
        agents = {
            "researcher": self.registry.get("researcher"),
            "coder": self.registry.get("coder"),
            "critic": self.registry.get("critic"),
        }
        
        for round_num in range(self.max_rounds):
            print(f"[Peer-to-Peer] Round {round_num + 1}")
            
            for name, agent in agents.items():
                if not agent:
                    continue
                
                # Each agent contributes based on shared context
                prompt = f"""Collaborate on this task. Current shared context:

{shared_context}

Your role: {name}
Contribute your expertise. Build on others' contributions."""
                
                contribution = agent.process(prompt)
                shared_context += f"\n--- {name} (Round {round_num+1}) ---\n{contribution}\n"
        
        # Final synthesis by summarizer
        summarizer = self.registry.get("summarizer")
        if summarizer:
            final_prompt = f"""Synthesize this collaborative discussion into final output:

{shared_context}"""
            return summarizer.process(final_prompt)
        
        return shared_context


# ===========================================
# LangGraph Multi-Agent Implementation
# ===========================================

if LANGGRAPH_AVAILABLE:
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
    from langgraph.checkpoint.memory import MemorySaver
    from typing_extensions import TypedDict
    
    class MultiAgentState(TypedDict):
        messages: Annotated[Sequence[BaseMessage], "Messages"]
        user_request: str
        current_agent: str
        task_queue: List[Dict[str, Any]]
        results: Dict[str, Any]
        iteration: int
        final_output: str
    
    def create_langgraph_multi_agent(config: MultiAgentConfig, registry: AgentRegistry):
        """Create LangGraph multi-agent workflow"""
        
        supervisor = registry.get("supervisor")
        researcher = registry.get("researcher")
        coder = registry.get("coder")
        critic = registry.get("critic")
        summarizer = registry.get("summarizer")
        
        llm = registry.llm
        
        def supervisor_node(state: MultiAgentState):
            """Supervisor analyzes and delegates"""
            if state["iteration"] == 0:
                # Initial decomposition
                tasks = supervisor.decompose_task(state["user_request"])
                return {
                    "task_queue": tasks,
                    "results": {},
                    "iteration": 1,
                    "current_agent": "supervisor",
                }
            else:
                # Check if all tasks done
                if not state["task_queue"]:
                    return {"current_agent": "summarize"}
                
                # Get next task
                next_task = state["task_queue"][0]
                return {"current_agent": next_task["agent"], "task_queue": state["task_queue"]}
        
        def researcher_node(state: MultiAgentState):
            task = state["task_queue"][0] if state["task_queue"] else {}
            result = researcher.process(task.get("task", ""))
            
            # Update state
            new_results = dict(state["results"])
            new_results["researcher"] = result
            
            new_queue = state["task_queue"][1:] if state["task_queue"] else []
            
            return {
                "results": new_results,
                "task_queue": new_queue,
                "iteration": state["iteration"] + 1,
            }
        
        def coder_node(state: MultiAgentState):
            task = state["task_queue"][0] if state["task_queue"] else {}
            # Include research results
            research = state["results"].get("researcher", "")
            input_data = f"{task.get('task', '')}\n\nResearch Context:\n{research}"
            result = coder.process(input_data)
            
            new_results = dict(state["results"])
            new_results["coder"] = result
            
            new_queue = state["task_queue"][1:] if state["task_queue"] else []
            
            return {
                "results": new_results,
                "task_queue": new_queue,
                "iteration": state["iteration"] + 1,
            }
        
        def critic_node(state: MultiAgentState):
            task = state["task_queue"][0] if state["task_queue"] else {}
            code = state["results"].get("coder", "")
            input_data = f"{task.get('task', '')}\n\nCode to Review:\n{code}"
            result = critic.process(input_data)
            
            new_results = dict(state["results"])
            new_results["critic"] = result
            
            new_queue = state["task_queue"][1:] if state["task_queue"] else []
            
            return {
                "results": new_results,
                "task_queue": new_queue,
                "iteration": state["iteration"] + 1,
            }
        
        def summarize_node(state: MultiAgentState):
            synthesis_input = f"Original Request: {state['user_request']}\n\n"
            for agent_name, result in state["results"].items():
                synthesis_input += f"--- {agent_name.upper()} ---\n{result}\n\n"
            
            final = summarizer.process(synthesis_input)
            return {"final_output": final, "current_agent": "done"}
        
        # Build graph
        workflow = StateGraph(MultiAgentState)
        
        workflow.add_node("supervisor", supervisor_node)
        workflow.add_node("researcher", researcher_node)
        workflow.add_node("coder", coder_node)
        workflow.add_node("critic", critic_node)
        workflow.add_node("summarize", summarize_node)
        
        workflow.set_entry_point("supervisor")
        
        def route(state):
            agent = state.get("current_agent", "supervisor")
            if agent == "supervisor":
                return "supervisor"
            elif agent == "researcher":
                return "researcher"
            elif agent == "coder":
                return "coder"
            elif agent == "critic":
                return "critic"
            elif agent == "summarize":
                return "summarize"
            return "done"
        
        workflow.add_conditional_edges("supervisor", route, {
            "supervisor": "supervisor",
            "researcher": "researcher",
            "coder": "coder",
            "critic": "critic",
            "summarize": "summarize",
        })
        
        workflow.add_edge("researcher", "supervisor")
        workflow.add_edge("coder", "supervisor")
        workflow.add_edge("critic", "supervisor")
        workflow.add_edge("summarize", END)
        
        memory = MemorySaver()
        return workflow.compile(checkpointer=memory)


# ===========================================
# AutoGen Integration (Example)
# ===========================================

def create_autogen_agents(config: MultiAgentConfig):
    """Example AutoGen agent creation (requires autogen installed)"""
    try:
        import autogen
        
        llm_config = {
            "model": config.chat_model,
            "api_key": os.getenv("GOOGLE_API_KEY") if config.llm_provider == LLMProvider.GEMINI else os.getenv("OPENAI_API_KEY"),
            "temperature": config.temperature,
        }
        
        # User proxy
        user_proxy = autogen.UserProxyAgent(
            name="User",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=10,
        )
        
        # Assistant agents
        researcher = autogen.AssistantAgent(
            name="Researcher",
            system_message="You are a researcher. Find information and synthesize findings.",
            llm_config=llm_config,
        )
        
        coder = autogen.AssistantAgent(
            name="Coder",
            system_message="You are a coder. Write clean, tested code.",
            llm_config=llm_config,
        )
        
        critic = autogen.AssistantAgent(
            name="Critic",
            system_message="You are a critic. Review code and find issues.",
            llm_config=llm_config,
        )
        
        # Group chat
        group_chat = autogen.GroupChat(
            agents=[user_proxy, researcher, coder, critic],
            messages=[],
            max_round=10,
        )
        
        manager = autogen.GroupChatManager(
            groupchat=group_chat,
            llm_config=llm_config,
        )
        
        return manager
    
    except ImportError:
        print("[AutoGen] Not installed. Run: pip install pyautogen")
        return None


# ===========================================
# CrewAI Integration (Example)
# ===========================================

def create_crewai_agents(config: MultiAgentConfig):
    """Example CrewAI agent creation (requires crewai installed)"""
    try:
        from crewai import Agent, Task, Crew, Process
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        llm = ChatGoogleGenerativeAI(
            model=config.chat_model,
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=config.temperature,
        )
        
        researcher = Agent(
            role="Researcher",
            goal="Find and synthesize relevant information",
            backstory="Expert at finding technical information and best practices",
            llm=llm,
            verbose=True,
        )
        
        coder = Agent(
            role="Senior Developer",
            goal="Write production-ready code",
            backstory="Experienced developer who writes clean, tested code",
            llm=llm,
            verbose=True,
        )
        
        critic = Agent(
            role="Code Reviewer",
            goal="Find issues and improve code quality",
            backstory="Meticulous reviewer focused on correctness and maintainability",
            llm=llm,
            verbose=True,
        )
        
        return {
            "researcher": researcher,
            "coder": coder,
            "critic": critic,
        }
    
    except ImportError:
        print("[CrewAI] Not installed. Run: pip install crewai")
        return None


# ===========================================
# Demo Documents & Main
# ===========================================

def run_demo():
    """Run multi-agent demonstration"""
    print("🤝 Starting Multi-Agent Systems Demo")
    print("=" * 60)
    
    # Configuration
    config = MultiAgentConfig(
        llm_provider=LLMProvider.GEMINI,
        chat_model="gemini-2.0-flash-exp",
        coordination_pattern=CoordinationPattern.SUPERVISOR,
        temperature=0.7,
        max_tokens=4096,
        agents=[
            AgentRole.SUPERVISOR,
            AgentRole.RESEARCHER,
            AgentRole.CODER,
            AgentRole.CRITIC,
            AgentRole.SUMMARIZER,
        ]
    )
    
    # Initialize registry
    registry = AgentRegistry(config)
    print(f"Initialized agents: {list(registry.agents.keys())}")
    
    # Test requests
    test_requests = [
        "Create a Python function that implements binary search with comprehensive tests",
        "Research best practices for REST API design and create a style guide",
        "Design a caching strategy for a high-traffic web application",
    ]
    
    # Test different coordination patterns
    patterns = {
        "Supervisor": SupervisorCoordination(registry),
        "Sequential": SequentialCoordination(registry),
        "Competitive": CompetitiveCoordination(registry),
        "Peer-to-Peer": PeerToPeerCoordination(registry),
    }
    
    for request in test_requests:
        print(f"\n{'='*60}")
        print(f"REQUEST: {request}")
        print(f"{'='*60}")
        
        for pattern_name, coordinator in patterns.items():
            print(f"\n--- {pattern_name} Pattern ---")
            try:
                start = time.time()
                result = coordinator.execute(request)
                elapsed = time.time() - start
                print(f"Completed in {elapsed:.2f}s")
                print(f"Result preview: {result[:300]}...")
            except Exception as e:
                print(f"Error: {e}")
    
    # Test LangGraph if available
    if LANGGRAPH_AVAILABLE:
        print(f"\n{'='*60}")
        print("TESTING LANGGRAPH MULTI-AGENT")
        print(f"{'='*60}")
        
        try:
            graph = create_langgraph_multi_agent(config, registry)
            
            initial_state = {
                "messages": [HumanMessage(content=test_requests[0])],
                "user_request": test_requests[0],
                "current_agent": "supervisor",
                "task_queue": [],
                "results": {},
                "iteration": 0,
                "final_output": "",
            }
            
            result = graph.invoke(initial_state, {"configurable": {"thread_id": "demo"}})
            print(f"LangGraph Result: {result.get('final_output', 'No output')[:500]}...")
        except Exception as e:
            print(f"LangGraph error: {e}")
    
    print(f"\n{'='*60}")
    print("Demo complete!")


if __name__ == "__main__":
    run_demo()