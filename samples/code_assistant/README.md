> **Design proposal.** The Python service and commands below describe a future extension. Run the [working local exercise](../README.md) with `node samples/run.mjs 3` from the repository root.

# Code Assistant

An AI-powered coding assistant that helps write, debug, refactor, and document code.

## Features

- **Code Generation** - Write functions, classes, modules from descriptions
- **Debugging** - Identify and fix bugs with explanations
- **Refactoring** - Improve code quality, performance, readability
- **Test Generation** - Write comprehensive unit/integration tests
- **Documentation** - Generate docstrings, READMEs, API docs
- **Code Explanation** - Explain complex code in plain English
- **Multi-language** - Python, JavaScript, TypeScript, Go, Rust, etc.

## Architecture

```
User Request
    │
    ▼
┌─────────────────┐
│  Intent Router  │ ──▶ Classify: generate/debug/refactor/test/doc/explain
└────────┬────────┘
         │
    ┌────┴────┬────────┬────────┐
    ▼         ▼        ▼        ▼
┌──────┐ ┌──────┐ ┌──────┐ ┌──────┐
│Generate│ │Debug │ │Refactor│Test  │
│Agent   │ │Agent │ │Agent   │Agent │
└──┬───┘ └──┬───┘ └──┬───┘ └──┬───┘
   │        │        │        │
   └────────┼────────┼────────┘
            ▼
    ┌─────────────────┐
    │  Code Executor  │ ──▶ Run code, tests, linters
    │  (Sandboxed)    │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────┐
    │  Response       │ ──▶ Format output with explanations
    │  Formatter      │
    └─────────────────┘
```

## Installation

```bash
cd samples/code_assistant
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your API keys
```

## Usage

### CLI
```bash
# Generate code
python main.py generate "Create a REST API for a todo app with FastAPI"

# Debug code
python main.py debug --file buggy_code.py "Fix the off-by-one error"

# Refactor
python main.py refactor --file legacy.py "Modernize with type hints and async"

# Generate tests
python main.py test --file my_module.py "Write pytest tests with 90% coverage"

# Explain code
python main.py explain --file complex_algorithm.py
```

### Python API
```python
from code_assistant import CodeAssistant

assistant = CodeAssistant()

# Generate
code = await assistant.generate("Async HTTP client with retry logic")

# Debug
fix = await assistant.debug(buggy_code, "Infinite loop in parser")

# Refactor
improved = await assistant.refactor(legacy_code, "Add type hints, use dataclasses")

# Test
tests = await assistant.generate_tests(source_code, "pytest with mocking")

# Explain
explanation = await assistant.explain(complex_code)
```

### REST API
```bash
uvicorn api.main:app --reload
```

Endpoints:
- `POST /generate` - Generate code
- `POST /debug` - Debug code
- `POST /refactor` - Refactor code
- `POST /test` - Generate tests
- `POST /explain` - Explain code
- `POST /document` - Generate documentation

## Configuration

See `config.py`:
- `DEFAULT_LANGUAGE` - Default programming language
- `ENABLE_EXECUTION` - Allow code execution (sandboxed)
- `MAX_TOKENS` - Token limit for responses
- `TEMPERATURE` - Creativity vs precision

## Project Structure

```
code_assistant/
├── main.py              # CLI entry point
├── config.py            # Configuration
├── requirements.txt     # Dependencies
├── .env.example         # Environment template
├── code_assistant/
│   ├── __init__.py
│   ├── router.py        # Intent classification
│   ├── generator.py     # Code generation
│   ├── debugger.py      # Debugging
│   ├── refactorer.py    # Refactoring
│   ├── test_generator.py# Test generation
│   ├── explainer.py     # Code explanation
│   ├── documenter.py    # Documentation
│   ├── executor.py      # Sandboxed execution
│   └── models.py        # Data models
├── api/
│   └── main.py          # FastAPI endpoints
└── tests/
    └── test_assistant.py
```

## Example Usage

### Generate
```python
code = await assistant.generate(
    "Create a Python class for a rate limiter using token bucket algorithm",
    language="python",
    include_tests=True,
    include_docs=True
)
```

Output:
```python
"""Token bucket rate limiter implementation."""

import time
import threading
from dataclasses import dataclass
from typing import Optional


@dataclass
class RateLimitConfig:
    """Configuration for rate limiter."""
    rate: float  # tokens per second
    burst: int   # maximum bucket size


class TokenBucketRateLimiter:
    """Thread-safe token bucket rate limiter."""
    
    def __init__(self, config: RateLimitConfig):
        self.config = config
        self._tokens = float(config.burst)
        self._last_update = time.monotonic()
        self._lock = threading.Lock()
    
    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_update
        self._tokens = min(self.config.burst, self._tokens + elapsed * self.config.rate)
        self._last_update = now
    
    def acquire(self, tokens: int = 1, timeout: Optional[float] = None) -> bool:
        """Acquire tokens, blocking until available."""
        deadline = time.monotonic() + timeout if timeout else None
        
        while True:
            with self._lock:
                self._refill()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return True
            
            if deadline and time.monotonic() >= deadline:
                return False
            time.sleep(0.01)
    
    def try_acquire(self, tokens: int = 1) -> bool:
        """Try to acquire tokens without blocking."""
        with self._lock:
            self._refill()
            if self._tokens >= tokens:
                self._tokens -= tokens
                return True
        return False


# Tests
import pytest
import time


def test_rate_limiter_basic():
    limiter = TokenBucketRateLimiter(RateLimitConfig(rate=10, burst=5))
    assert limiter.try_acquire(3) == True
    assert limiter.try_acquire(3) == False  # Only 2 left


def test_rate_limiter_refill():
    limiter = TokenBucketRateLimiter(RateLimitConfig(rate=100, burst=10))
    limiter.try_acquire(10)
    time.sleep(0.15)  # Should refill ~15 tokens, capped at 10
    assert limiter.try_acquire(5) == True
```

## Sandboxed Execution

Code execution uses a secure sandbox:
- Isolated filesystem
- No network access
- CPU/memory limits
- Timeout enforcement

```python
result = await executor.run("""
def fibonacci(n):
    if n <= 1:
        return n
    return fibonacci(n-1) + fibonacci(n-2)

print(fibonacci(10))
""")
# Output: 55
```

## Extending

Add new language support in `generator.py`:
```python
class RustGenerator(LanguageGenerator):
    def generate(self, prompt: str) -> CodeResult:
        # Rust-specific generation
        pass
```

Register in `router.py`:
```python
LANGUAGE_GENERATORS = {
    "python": PythonGenerator(),
    "javascript": JavaScriptGenerator(),
    "rust": RustGenerator(),
}
```
