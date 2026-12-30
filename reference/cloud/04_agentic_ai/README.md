# Tutorial 4: Agentic AI Fundamentals

Welcome to the Agentic AI Fundamentals tutorial! This module covers the core concepts of building AI agents that can reason, plan, use tools, and maintain memory.

## Overview

In this tutorial, you'll learn:
- **Agent Architecture** - Core components: LLM, Tools, Memory, Planning
- **Tool Use & Function Calling** - Structured tool definitions, execution, error handling
- **Planning & Reasoning** - Chain-of-thought, ReAct, Tree-of-Thoughts, Plan-and-Execute
- **Memory Systems** - Short-term (conversation), Long-term (vector), Episodic, Semantic
- **Agent Frameworks** - LangGraph, AutoGen, CrewAI comparison
- **Evaluation & Debugging** - Trajectories, observability, testing

## Prerequisites

- Python 3.10+
- Completed Tutorials 1-3
- Install required packages:

```sh
pip install langgraph langchain langchain-openai langchain-anthropic langchain-google-genai langchain-community python-dotenv
```

## Files

- `agentic_ai.ipynb`: Comprehensive notebook with explanations
- `agentic_ai.py`: Equivalent Python script
- `README.md`: This file

## Key Concepts (with References)

### 1. What is an AI Agent?
**Definition**: An AI agent is a system that uses an LLM as its "brain" to:
- **Reason** about tasks and decompose them
- **Plan** sequences of actions
- **Act** using tools (APIs, code execution, search, etc.)
- **Remember** context across interactions
- **Learn** from feedback and outcomes

**Key References**:
- "Generative Agents: Interactive Simulacra of Human Behavior" (Park et al., 2023) - https://arxiv.org/abs/2304.03442
- "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., 2022) - https://arxiv.org/abs/2210.03629
- LangChain Agents Guide: https://python.langchain.com/docs/concepts/agents/

### 2. Tool Use & Function Calling
**Concept**: LLMs can invoke structured functions/tools to interact with the world.

**Standards**:
- **OpenAI Function Calling**: https://platform.openai.com/docs/guides/function-calling
- **Anthropic Tool Use**: https://docs.anthropic.com/en/docs/tool-use
- **Google Function Calling**: https://ai.google.dev/gemini-api/docs/function-calling

**Best Practices**:
- Clear, descriptive function schemas with JSON Schema
- Type hints and validation (Pydantic)
- Error handling and retries
- Tool result formatting for LLM consumption

### 3. Planning & Reasoning Patterns

#### Chain-of-Thought (CoT)
**Paper**: "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models" (Wei et al., 2022)
**Reference**: https://arxiv.org/abs/2201.11903

Let the model "think step by step" before answering.

#### ReAct (Reasoning + Acting)
**Paper**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., 2022)
**Reference**: https://arxiv.org/abs/2210.03629

Interleave reasoning traces with action execution:
```
Thought: I need to find the population of Paris
Action: Search("Paris population 2024")
Observation: 2.1 million
Thought: Now I can answer
Action: Finish("Paris has 2.1 million people")
```

#### Plan-and-Execute
**Reference**: LangGraph Plan-and-Execute: https://langchain-ai.github.io/langgraph/how-tos/plan-and-execute/

Separate planning from execution:
1. **Planner**: Creates a step-by-step plan
2. **Executor**: Executes each step, can re-plan

#### Tree-of-Thoughts (ToT)
**Paper**: "Tree of Thoughts: Deliberate Problem Solving with Large Language Models" (Yao et al., 2023)
**Reference**: https://arxiv.org/abs/2305.10601

Explore multiple reasoning paths, backtrack, evaluate.

### 4. Memory Systems

#### Short-term Memory (Conversation Buffer)
- Recent conversation history
- Sliding window or token-based truncation
- LangChain: `ConversationBufferMemory`, `ConversationBufferWindowMemory`

#### Long-term Memory (Vector Store)
- Semantic retrieval of past interactions
- Embed conversations, retrieve relevant context
- LangChain: `VectorStoreRetrieverMemory`

#### Episodic Memory
- Specific events/experiences with timestamps
- "What happened when..."
- Can be implemented with vector store + metadata

#### Semantic Memory
- Facts, concepts, knowledge extracted from interactions
- "User prefers Python over JavaScript"
- Entity extraction + knowledge graph

#### Working Memory (Scratchpad)
- Temporary state during task execution
- Intermediate results, plans, variables
- LangGraph: StateGraph with typed state

**Reference**: "Memory in LLM Agents" - https://python.langchain.com/docs/concepts/memory/

### 5. Agent Frameworks Comparison

| Framework | Best For | Learning Curve | Production Ready |
|-----------|----------|----------------|------------------|
| **LangGraph** | Complex workflows, stateful agents, human-in-the-loop | Medium | ✅ Yes |
| **AutoGen** | Multi-agent conversations, code generation | Low | ✅ Yes |
| **CrewAI** | Role-based agents, business processes | Low | ✅ Yes |
| **LangChain Agents** | Simple ReAct agents | Low | ⚠️ Legacy |
| **OpenAI Assistants API** | Quick prototyping, hosted | Low | ✅ Yes |

**Recommendation**: **LangGraph** for production systems (stateful, controllable, observable)

### 6. Agent Evaluation & Observability

**Key Metrics**:
- Task success rate
- Trajectory efficiency (steps to completion)
- Tool usage accuracy
- Hallucination rate
- User satisfaction

**Tools**:
- **LangSmith**: https://docs.smith.langchain.com/ - Traces, evaluation, debugging
- **LangGraph Studio**: Visual debugging for LangGraph
- **Weights & Biases**: https://wandb.ai/ - Experiment tracking
- **Arize Phoenix**: https://arize.com/phoenix/ - Open-source observability

## How to Run

1. Add your API keys to a `.env` file (see `.env.example`)
2. Run the notebook or script:
   - Notebook: Open in Jupyter and run each cell
   - Script: `python agentic_ai.py`
3. Experiment with different agent configurations

## Next Steps

- Proceed to Tutorial 5: Agentic RAG (Agents with Retrieval)
- Build custom tools for your domain
- Implement multi-agent systems (Tutorial 6)

---

## References & Further Reading

### Foundational Papers
1. **ReAct**: "ReAct: Synergizing Reasoning and Acting in Language Models" (Yao et al., 2022) - https://arxiv.org/abs/2210.03629
2. **Chain-of-Thought**: "Chain-of-Thought Prompting Elicits Reasoning" (Wei et al., 2022) - https://arxiv.org/abs/2201.11903
3. **Tree-of-Thoughts**: "Tree of Thoughts: Deliberate Problem Solving" (Yao et al., 2023) - https://arxiv.org/abs/2305.10601
4. **Generative Agents**: "Generative Agents: Interactive Simulacra" (Park et al., 2023) - https://arxiv.org/abs/2304.03442
5. **Plan-and-Execute**: "Plan-and-Solve Prompting" (Wang et al., 2023) - https://arxiv.org/abs/2305.04091

### Expert Resources
- **Andrej Karpathy's "Zero to Hero"**: https://github.com/karpathy/nn-zero-to-hero
- **Karpathy's LLM Training (llm.c)**: https://github.com/karpathy/llm.c
- **Karpathy's "State of GPT"**: https://www.youtube.com/watch?v=bZQun8Y4L2A
- **LangGraph Documentation**: https://langchain-ai.github.io/langgraph/
- **LangChain Agents Guide**: https://python.langchain.com/docs/concepts/agents/

### Agent Frameworks
- **LangGraph**: https://github.com/langchain-ai/langgraph
- **AutoGen**: https://github.com/microsoft/autogen
- **CrewAI**: https://github.com/joaomdmoura/crewAI
- **OpenAI Assistants**: https://platform.openai.com/docs/assistants/overview

### Memory & Planning
- **LangChain Memory**: https://python.langchain.com/docs/concepts/memory/
- **LangGraph State**: https://langchain-ai.github.io/langgraph/concepts/state/
- **Reflexion**: "Reflexion: Language Agents with Verbal Reinforcement Learning" (Shinn et al., 2023) - https://arxiv.org/abs/2303.11366

### Observability
- **LangSmith**: https://docs.smith.langchain.com/
- **LangGraph Studio**: https://github.com/langchain-ai/langgraph-studio
- **Arize Phoenix**: https://github.com/Arize-ai/phoenix