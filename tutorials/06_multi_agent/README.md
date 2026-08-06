# Tutorial 6: Multi-Agent Systems

Welcome to the Multi-Agent Systems tutorial! This module covers building systems where multiple specialized agents collaborate to solve complex tasks.

## Overview

In this tutorial, you'll learn:
- **Multi-Agent Architectures** - Hierarchical, peer-to-peer, supervisor patterns
- **Agent Communication** - Message passing, shared state, delegation
- **Specialization & Roles** - Researcher, Coder, Critic, Planner, Executor
- **Coordination Patterns** - Sequential, parallel, competitive, collaborative
- **Frameworks** - LangGraph, AutoGen, CrewAI comparison
- **Real-world Applications** - Code generation, research, content creation

## Prerequisites

- Python 3.10+
- Completed Tutorials 1-5
- Install required packages:

```sh
pip install langgraph langchain langchain-openai langchain-anthropic langchain-google-genai autogen crewai python-dotenv
```

## Files

- `multi_agent.ipynb`: Comprehensive notebook with explanations
- `multi_agent.py`: Equivalent Python script
- `README.md`: This file

## Key Concepts (with References)

### 1. Why Multi-Agent Systems?
**Single Agent Limitations**:
- Limited context window for complex tasks
- Difficult to optimize for multiple objectives
- Single point of failure
- Hard to maintain and debug specialized skills

**Multi-Agent Benefits**:
- **Specialization**: Each agent excels at one thing
- **Parallelism**: Multiple agents work simultaneously
- **Robustness**: Failure isolation, redundancy
- **Scalability**: Add agents for new capabilities
- **Human-like**: Mimics team collaboration

**Reference**: "Generative Agents: Interactive Simulacra of Human Behavior" (Park et al., 2023) - https://arxiv.org/abs/2304.03442

### 2. Multi-Agent Architectures

#### Supervisor/Orchestrator Pattern
```
User → Supervisor → [Agent A, Agent B, Agent C] → Supervisor → User
```
- Supervisor decomposes task, delegates, aggregates results
- **Best for**: Complex tasks with clear sub-tasks
- **LangGraph**: Supervisor node with conditional edges

#### Hierarchical Pattern
```
Manager → Team Lead A → [Worker A1, Worker A2]
       → Team Lead B → [Worker B1, Worker B2]
```
- Multi-level delegation
- **Best for**: Large-scale tasks, organizational structures

#### Peer-to-Peer / Collaborative
```
Agent A ↔ Agent B ↔ Agent C
```
- Agents communicate directly, negotiate
- **Best for**: Creative tasks, debate, consensus-building

#### Sequential Pipeline
```
Agent A → Agent B → Agent C → Output
```
- Output of one feeds into next
- **Best for**: Assembly lines, multi-stage processing

#### Competitive / Debate
```
Agent A (Pro) ↔ Agent B (Con) → Judge → Decision
```
- Multiple perspectives, synthesis
- **Best for**: Decision making, code review, fact-checking

### 3. Agent Communication Patterns

#### Shared State (Blackboard)
- All agents read/write to shared memory
- LangGraph: Shared state in StateGraph

#### Message Passing
- Explicit messages between agents
- AutoGen: Conversation-based

#### Delegation/Tool Calling
- Supervisor invokes sub-agents as tools
- LangGraph: Sub-agent as ToolNode

#### Event-Driven
- Agents react to events/triggers
- Pub/sub patterns

### 4. Common Agent Roles

| Role | Responsibility | Tools/Skills |
|------|---------------|--------------|
| **Planner** | Decompose tasks, create plans | Reasoning, task decomposition |
| **Researcher** | Find information, synthesize | Web search, RAG, APIs |
| **Coder** | Write, debug, test code | Code execution, linters, tests |
| **Critic/Reviewer** | Evaluate quality, find issues | Analysis, checklists |
| **Executor** | Run operations, deploy | Shell, APIs, infrastructure |
| **Summarizer** | Condense information | Synthesis, formatting |

### 5. Frameworks Comparison

| Feature | LangGraph | AutoGen | CrewAI |
|---------|-----------|---------|--------|
| **State Management** | ✅ Explicit, typed | ⚠️ Implicit | ⚠️ Implicit |
| **Human-in-the-loop** | ✅ Native | ✅ Supported | ⚠️ Limited |
| **Parallel Execution** | ✅ Native | ✅ Native | ✅ Native |
| **Visual Debugging** | ✅ LangGraph Studio | ❌ | ❌ |
| **Learning Curve** | Medium | Low | Low |
| **Production Ready** | ✅ | ✅ | ✅ |
| **Best For** | Complex workflows | Conversational agents | Role-based teams |

**Recommendation**: **LangGraph** for production systems requiring control, observability, and state management.

### 6. Coordination Mechanisms

#### Consensus Building
- Agents vote or negotiate
- Weighted by confidence/expertise

#### Conflict Resolution
- Supervisor arbitrates
- Evidence-based decision
- Human escalation

#### Knowledge Sharing
- Shared vector store
- Communication logs
- Learned procedures

## How to Run

1. Add your API keys to a `.env` file (see `.env.example`)
2. Run the notebook or script:
   - Notebook: Open in Jupyter and run each cell
   - Script: `python multi_agent.py`
3. Experiment with different team configurations

## Next Steps

- Proceed to Tutorial 7: Evaluation & Observability
- Build domain-specific multi-agent teams
- Implement evaluation with RAGAS

---

## References & Further Reading

### Foundational Papers
1. **Generative Agents**: Park et al., 2023 - https://arxiv.org/abs/2304.03442
2. **AutoGen**: "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (Wu et al., 2023) - https://arxiv.org/abs/2308.08155
3. **MetaGPT**: "MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework" (Hong et al., 2023) - https://arxiv.org/abs/2308.00352
4. **ChatDev**: "Communicative Agents for Software Development" (Qian et al., 2023) - https://arxiv.org/abs/2307.07924

### Framework Documentation
- **LangGraph Multi-Agent**: https://langchain-ai.github.io/langgraph/tutorials/multi_agent/
- **AutoGen**: https://microsoft.github.io/autogen/
- **CrewAI**: https://docs.crewai.com/

### Expert Resources
- **Andrej Karpathy's "Zero to Hero"**: https://github.com/karpathy/nn-zero-to-hero
- **Karpathy's LLM Training (llm.c)**: https://github.com/karpathy/llm.c
- **LangGraph Documentation**: https://langchain-ai.github.io/langgraph/