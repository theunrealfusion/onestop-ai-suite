# Agent Best Practices

Best practices for building reliable, maintainable agentic AI systems.

---

## Agent Design Principles

### Single Responsibility

Each agent should have one clear purpose:
- **Researcher**: Information gathering only
- **Coder**: Code generation only
- **Critic**: Evaluation only
- **Planner**: Task decomposition only

```python
# Good: Specialized agents
class ResearcherAgent:
    def research(self, query: str) -> ResearchResult: ...

class CoderAgent:
    def write_code(self, spec: str) -> CodeResult: ...

# Bad: Monolithic agent
class SuperAgent:
    def research(self, query: str): ...
    def write_code(self, spec: str): ...
    def critique(self, code: str): ...
    def plan(self, task: str): ...
```

### Explicit Interfaces

Define clear input/output contracts:
```python
from pydantic import BaseModel
from typing import List, Optional

class AgentInput(BaseModel):
    task: str
    context: Optional[str] = None
    constraints: List[str] = []

class AgentOutput(BaseModel):
    result: str
    confidence: float
    sources: List[str] = []
    next_actions: List[str] = []
```

### State Management

Use explicit state, not implicit conversation history:
```python
from typing import TypedDict, List
from langgraph.graph import StateGraph

class AgentState(TypedDict):
    task: str
    plan: List[str]
    completed_steps: List[str]
    current_step: int
    results: dict
    errors: List[str]
```

---

## Tool Design

### Tool Contracts

Every tool must have:
- Clear name and description
- Typed input schema (Pydantic)
- Typed output schema
- Error handling
- Idempotency where possible

```python
from pydantic import BaseModel, Field
from langchain_core.tools import tool

class SearchInput(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    max_results: int = Field(default=10, ge=1, le=50)

class SearchResult(BaseModel):
    title: str
    url: str
    snippet: str
    score: float

@tool("web_search", args_schema=SearchInput, return_direct=False)
def web_search(query: str, max_results: int = 10) -> List[SearchResult]:
    """Search the web for information."""
    # Implementation
    pass
```

### Tool Categories

| Category | Examples | Timeout |
|----------|----------|---------|
| **Read-only** | Search, DB query, File read | 10-30s |
| **Compute** | Calculator, Code exec, Transform | 30-120s |
| **Write** | File write, API call, DB insert | 10-60s |
| **Long-running** | Training, Batch process | Async only |

---

## Reasoning Patterns

### ReAct (Reasoning + Acting)

Standard pattern for tool-use agents:
```
Thought: I need to find the population of Tokyo
Action: search("Tokyo population 2024")
Observation: 37 million (2024 estimate)
Thought: Now I can answer
Final Answer: Tokyo has ~37 million people
```

Implementation:
```python
REACT_PROMPT = """You have access to tools. Use this format:

Thought: Your reasoning
Action: tool_name
Action Input: {"param": "value"}
Observation: tool result
... (repeat)
Thought: I have enough information
Final Answer: Your answer"""

def react_loop(query: str, max_iterations: int = 10) -> str:
    messages = [SystemMessage(REACT_PROMPT), HumanMessage(query)]
    
    for _ in range(max_iterations):
        response = llm_with_tools.invoke(messages)
        messages.append(response)
        
        if not response.tool_calls:
            if "Final Answer:" in response.content:
                return response.content.split("Final Answer:")[-1].strip()
            continue
            
        for tool_call in response.tool_calls:
            result = execute_tool(tool_call)
            messages.append(ToolMessage(result, tool_call_id=tool_call["id"]))
    
    return "Max iterations reached"
```

### Plan-and-Execute

For complex multi-step tasks:
```python
PLANNER_PROMPT = """Create a step-by-step plan to accomplish the task.
Return JSON array of steps with agent assignments."""

EXECUTOR_PROMPT = """Execute this single step. Return result or error."""

async def plan_and_execute(task: str) -> str:
    # 1. Plan
    plan = await planner.ainvoke({"task": task})
    steps = parse_plan(plan)
    
    # 2. Execute
    results = {}
    for step in steps:
        if step.depends_on:
            step.input = {**step.input, **{d: results[d] for d in step.depends_on}}
        results[step.id] = await executor.ainvoke(step)
    
    # 3. Synthesize
    return await synthesizer.ainvoke({"task": task, "results": results})
```

### Self-Correction (Reflexion/Self-RAG)

```python
CRITIQUE_PROMPT = """Evaluate your previous answer:
Task: {task}
Answer: {answer}
Context: {context}

Rate: 1-5 on accuracy, completeness, relevance.
If < 4, provide specific improvements needed."""

async def self_correct(task: str, initial_answer: str, context: str) -> str:
    critique = await critic.ainvoke({
        "task": task, 
        "answer": initial_answer, 
        "context": context
    })
    
    if critique.score >= 4:
        return initial_answer
    
    # Revise with critique feedback
    revised = await reviser.ainvoke({
        "task": task,
        "initial": initial_answer,
        "critique": critique.feedback,
        "context": context
    })
    return revised
```

---

## Memory Management

### Short-term (Conversation)
- Last 10-20 messages
- Sliding window or token-based truncation
- Include system prompt always

### Long-term (Vector)
- Embed and store key interactions
- Retrieve relevant history for context
- TTL-based cleanup

### Episodic (Events)
- Store significant events with timestamps
- "What happened when..." queries
- Structured event schema

### Working Memory (Scratchpad)
- Temporary variables during execution
- Intermediate results
- Clear after task completion

```python
class WorkingMemory:
    def __init__(self):
        self.variables = {}
        self.scratchpad = []
    
    def set(self, key: str, value: Any) -> None:
        self.variables[key] = value
    
    def get(self, key: str, default=None) -> Any:
        return self.variables.get(key, default)
    
    def note(self, observation: str) -> None:
        self.scratchpad.append({
            "timestamp": datetime.now(),
            "observation": observation
        })
    
    def clear(self) -> None:
        self.variables.clear()
        self.scratchpad.clear()
```

---

## Error Handling

### Retry with Backoff
```python
from tenacity import retry, stop_after_attempt, wait_exponential

@retry(
    wait=wait_exponential(multiplier=1, min=2, max=60),
    stop=stop_after_attempt(3)
)
async def robust_tool_call(tool, input_data):
    return await tool.ainvoke(input_data)
```

### Graceful Degradation
```python
async def resilient_agent(task: str) -> str:
    try:
        return await primary_agent(task)
    except ToolError as e:
        logger.warning(f"Primary failed: {e}, trying fallback")
        return await fallback_agent(task)
    except Exception as e:
        logger.error(f"All agents failed: {e}")
        return "I encountered an error. Please try again."
```

### Circuit Breaker
```python
class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60):
        self.failures = 0
        self.threshold = failure_threshold
        self.timeout = timeout
        self.last_failure = None
        self.open = False
    
    def call(self, func, *args, **kwargs):
        if self.open:
            if time.time() - self.last_failure > self.timeout:
                self.open = False  # Half-open
            else:
                raise CircuitOpenError()
        
        try:
            result = func(*args, **kwargs)
            self.failures = 0
            return result
        except Exception as e:
            self.failures += 1
            self.last_failure = time.time()
            if self.failures >= self.threshold:
                self.open = True
            raise
```

---

## Testing

### Unit Tests for Tools
```python
@pytest.mark.asyncio
async def test_calculator_tool():
    result = await calculator.ainvoke({"expression": "2 + 2"})
    assert result == "4"

@pytest.mark.asyncio
async def test_search_tool():
    results = await search.ainvoke({"query": "Python", "max_results": 3})
    assert len(results) == 3
    assert all(isinstance(r, SearchResult) for r in results)
```

### Integration Tests for Agents
```python
@pytest.mark.asyncio
async def test_research_agent():
    agent = ResearchAgent()
    result = await agent.research("What is RAG?")
    
    assert result.confidence > 0.7
    assert len(result.sources) > 0
    assert "retrieval" in result.result.lower()
```

### Trajectory Testing
```python
@pytest.mark.asyncio
async def test_agent_trajectory():
    trajectory = await run_agent("Calculate 15% of 240")
    
    # Verify steps
    assert any(s.type == "tool_call" and s.tool == "calculator" for s in trajectory.steps)
    assert any(s.type == "tool_result" and "360" in s.content for s in trajectory.steps)
    assert trajectory.success
```

---

## Monitoring & Observability

### Key Metrics
- **Task Success Rate**: % completed successfully
- **Trajectory Length**: Steps per task
- **Tool Usage**: Which tools, how often
- **Error Rate**: By type (tool, parsing, timeout)
- **Latency**: P50/P95 per task type
- **Cost**: Tokens/$ per task

### Logging
```python
import structlog

logger = structlog.get_logger()

def log_agent_step(agent: str, step: str, input: dict, output: dict, duration_ms: int):
    logger.info(
        "agent_step",
        agent=agent,
        step=step,
        input=input,
        output_summary=summarize(output),
        duration_ms=duration_ms
    )
```

---

## Security

### Input Validation
```python
class SafeToolInput(BaseModel):
    query: str = Field(..., max_length=1000)
    
    @field_validator("query")
    def no_injection(cls, v):
        forbidden = ["<script", "eval(", "exec(", "__import__"]
        if any(f in v.lower() for f in forbidden):
            raise ValueError("Potential injection detected")
        return v
```

### Sandboxed Execution
```python
# Use isolated environments for code execution
# - Docker containers with no network
# - gVisor / Firecracker microVMs
# - WASM runtimes (Pyodide, Wasmer)
# - Never use eval() directly
```

### Rate Limiting
```python
from collections import defaultdict
import time

class RateLimiter:
    def __init__(self, max_requests: int, window_seconds: int):
        self.max_requests = max_requests
        self.window = window_seconds
        self.requests = defaultdict(list)
    
    def check(self, key: str) -> bool:
        now = time.time()
        self.requests[key] = [t for t in self.requests[key] if now - t < self.window]
        
        if len(self.requests[key]) >= self.max_requests:
            return False
        
        self.requests[key].append(now)
        return True
```

---

## Checklist for Production Agents

- [ ] Single responsibility per agent
- [ ] Typed tool interfaces
- [ ] Explicit state management
- [ ] Retry logic with backoff
- [ ] Circuit breakers for external calls
- [ ] Sandboxed code execution
- [ ] Input validation on all tools
- [ ] Rate limiting per user
- [ ] Structured logging
- [ ] Trajectory tracking
- [ ] Unit tests for all tools
- [ ] Integration tests for workflows
- [ ] Evaluation pipeline
- [ ] Rollback capability
- [ ] Cost monitoring
- [ ] Security audit passed