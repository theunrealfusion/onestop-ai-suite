"""
Tutorial 7: Evaluation & Observability

This module implements comprehensive evaluation for RAG and agentic systems:
1. RAGAS Metrics - Faithfulness, Relevancy, Precision, Recall
2. Agent Evaluation - Trajectory analysis, success rates
3. Observability - LangSmith, Phoenix, OpenTelemetry integration
4. A/B Testing Framework
5. Production Monitoring - Drift detection, alerts

References:
- RAGAS: Es et al., 2023 - https://arxiv.org/abs/2309.15217
- AgentBench: Liu et al., 2023 - https://arxiv.org/abs/2308.03688
- LangSmith: https://docs.smith.langchain.com/
- Phoenix: https://arize.com/phoenix/
"""

import os
import json
import time
import asyncio
from datetime import datetime
from typing import List, Dict, Any, Optional, Literal, Callable
from dataclasses import dataclass, field
from enum import Enum
from abc import ABC, abstractmethod
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

# Core imports
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.documents import Document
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

# RAGAS
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        context_relevancy,
        answer_correctness,
    )
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError:
    RAGAS_AVAILABLE = False

# LangSmith
try:
    from langsmith import Client, traceable
    from langsmith.evaluation import evaluate as langsmith_evaluate
    from langsmith.schemas import Example, Run
    LANGSMITH_AVAILABLE = True
except ImportError:
    LANGSMITH_AVAILABLE = False

# Phoenix (Arize)
try:
    import phoenix as px
    from phoenix.evals import (
        OpenAIModel,
        llm_classify,
        llm_generate,
    )
    PHOENIX_AVAILABLE = True
except ImportError:
    PHOENIX_AVAILABLE = False

# OpenTelemetry
try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor
    from opentelemetry.exporter.jaeger.thrift import JaegerExporter
    from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
    from opentelemetry.instrumentation.langchain import LangchainInstrumentor
    OTEL_AVAILABLE = True
except ImportError:
    OTEL_AVAILABLE = False


# ===========================================
# Configuration & Data Classes
# ===========================================

class LLMProvider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    GEMINI = "gemini"

@dataclass
class EvalConfig:
    """Configuration for evaluation"""
    llm_provider: LLMProvider = LLMProvider.GEMINI
    chat_model: str = "gemini-2.0-flash-exp"
    judge_model: str = "gpt-4o-mini"  # For LLM-as-judge
    temperature: float = 0.0  # Deterministic for evaluation
    max_tokens: int = 4096
    
    # RAGAS settings
    ragas_metrics: List[str] = field(default_factory=lambda: [
        "faithfulness",
        "answer_relevancy",
        "context_precision",
        "context_recall",
        "context_relevancy",
    ])
    
    # Observability
    enable_langsmith: bool = False
    enable_phoenix: bool = False
    enable_otel: bool = False
    langsmith_project: str = "onestop-ai-suite-eval"
    phoenix_endpoint: str = "http://localhost:6006"
    otel_endpoint: str = "http://localhost:4317"


@dataclass
class RAGTestCase:
    """Single test case for RAG evaluation"""
    question: str
    ground_truth: str = ""  # Optional, for answer_correctness
    contexts: List[str] = field(default_factory=list)  # Retrieved contexts
    answer: str = ""  # Generated answer
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTrajectory:
    """Agent execution trajectory for evaluation"""
    task: str
    steps: List[Dict[str, Any]]
    final_answer: str
    success: bool
    ground_truth: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


@dataclass
class EvaluationResult:
    """Results from evaluation run"""
    test_name: str
    metrics: Dict[str, float]
    per_sample: List[Dict[str, Any]]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    config: Dict[str, Any] = field(default_factory=dict)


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
                temperature=kwargs.get("temperature", 0.0),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.ANTHROPIC:
            if not ANTHROPIC_AVAILABLE:
                raise ValueError("Anthropic not installed")
            return ChatAnthropic(
                model=model or "claude-3-haiku-20240307",
                api_key=os.getenv("ANTHROPIC_API_KEY"),
                temperature=kwargs.get("temperature", 0.0),
                max_tokens=kwargs.get("max_tokens", 4096),
            )
        elif provider == LLMProvider.GEMINI:
            if not GEMINI_AVAILABLE:
                raise ValueError("Google GenAI not installed")
            return ChatGoogleGenerativeAI(
                model=model or "gemini-2.0-flash-exp",
                google_api_key=os.getenv("GOOGLE_API_KEY"),
                temperature=kwargs.get("temperature", 0.0),
                max_output_tokens=kwargs.get("max_tokens", 4096),
            )
        else:
            raise ValueError(f"Unknown provider: {provider}")


# ===========================================
# RAGAS Evaluation
# ===========================================

class RAGASEvaluator:
    """RAGAS-based evaluation for RAG systems"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        
        if not RAGAS_AVAILABLE:
            raise ValueError("RAGAS not installed. Run: pip install ragas datasets")
        
        # Use judge model for evaluation
        self.judge_llm = LLMFactory.create(config.llm_provider, config.judge_model,
                                           temperature=config.temperature,
                                           max_tokens=config.max_tokens)
        
        # Map metric names to RAGAS metric objects
        self.metric_map = {
            "faithfulness": faithfulness,
            "answer_relevancy": answer_relevancy,
            "context_precision": context_precision,
            "context_recall": context_recall,
            "context_relevancy": context_relevancy,
            "answer_correctness": answer_correctness,
        }
    
    def prepare_dataset(self, test_cases: List[RAGTestCase]) -> Dataset:
        """Convert test cases to HuggingFace Dataset for RAGAS"""
        data = {
            "question": [],
            "answer": [],
            "contexts": [],
            "ground_truth": [],
        }
        
        for tc in test_cases:
            data["question"].append(tc.question)
            data["answer"].append(tc.answer)
            data["contexts"].append(tc.contexts)
            data["ground_truth"].append(tc.ground_truth)
        
        return Dataset.from_dict(data)
    
    def evaluate(self, test_cases: List[RAGTestCase], 
                 metrics: List[str] = None) -> EvaluationResult:
        """Run RAGAS evaluation"""
        
        metrics = metrics or self.config.ragas_metrics
        selected_metrics = [self.metric_map[m] for m in metrics if m in self.metric_map]
        
        if not selected_metrics:
            raise ValueError("No valid metrics selected")
        
        print(f"[RAGAS] Evaluating {len(test_cases)} test cases with {len(selected_metrics)} metrics")
        
        dataset = self.prepare_dataset(test_cases)
        
        # Run evaluation
        result = evaluate(
            dataset=dataset,
            metrics=selected_metrics,
            llm=self.judge_llm,
        )
        
        # Convert to our format
        metrics_dict = {}
        per_sample = []
        
        for metric_name in metrics:
            if metric_name in result:
                metrics_dict[metric_name] = float(result[metric_name])
        
        # Per-sample scores (if available)
        for i, tc in enumerate(test_cases):
            sample = {"question": tc.question, "answer": tc.answer}
            for metric_name in metrics:
                if f"{metric_name}_score" in result:
                    sample[metric_name] = float(result[f"{metric_name}_score"][i])
            per_sample.append(sample)
        
        return EvaluationResult(
            test_name=f"ragas_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            metrics=metrics_dict,
            per_sample=per_sample,
            config={"metrics": metrics, "num_samples": len(test_cases)}
        )
    
    def evaluate_single(self, question: str, answer: str, contexts: List[str],
                        ground_truth: str = "") -> Dict[str, float]:
        """Evaluate a single RAG response"""
        tc = RAGTestCase(
            question=question,
            answer=answer,
            contexts=contexts,
            ground_truth=ground_truth,
        )
        result = self.evaluate([tc])
        return result.metrics


# ===========================================
# Agent Evaluation
# ===========================================

class AgentEvaluator:
    """Evaluate agent trajectories and performance"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        self.llm = LLMFactory.create(config.llm_provider, config.chat_model,
                                     temperature=config.temperature,
                                     max_tokens=config.max_tokens)
        self.judge_llm = LLMFactory.create(config.llm_provider, config.judge_model,
                                           temperature=0.0,
                                           max_tokens=config.max_tokens)
    
    def evaluate_trajectory(self, trajectory: AgentTrajectory) -> Dict[str, Any]:
        """Evaluate a single agent trajectory"""
        
        # Task Success Evaluation
        success_prompt = f"""Evaluate if the agent successfully completed the task.

Task: {trajectory.task}
Final Answer: {trajectory.final_answer}
Ground Truth: {trajectory.ground_truth or "Not provided"}

Steps taken: {len(trajectory.steps)}

Rate success on:
1. Task Completion (0-1): Did it complete the requested task?
2. Accuracy (0-1): Is the answer factually correct?
3. Completeness (0-1): Does it address all aspects?

Return JSON:
{{
  "task_completion": 0.0-1.0,
  "accuracy": 0.0-1.0,
  "completeness": 0.0-1.0,
  "reasoning": "explanation"
}}"""
        
        response = self.judge_llm.invoke([
            SystemMessage(content="You are an evaluator assessing agent performance."),
            HumanMessage(content=success_prompt)
        ])
        
        try:
            success_eval = json.loads(response.content)
        except:
            success_eval = {
                "task_completion": 1.0 if trajectory.success else 0.0,
                "accuracy": 0.5,
                "completeness": 0.5,
                "reasoning": "Parse error"
            }
        
        # Tool Usage Evaluation
        tool_calls = [s for s in trajectory.steps if s.get("type") == "tool_call"]
        tool_results = [s for s in trajectory.steps if s.get("type") == "tool_result"]
        
        tool_accuracy = 1.0
        if tool_calls:
            # Check if tools were used appropriately
            tool_prompt = f"""Evaluate tool usage in this trajectory.

Task: {trajectory.task}
Tool Calls: {json.dumps(tool_calls, indent=2)}
Tool Results: {json.dumps(tool_results, indent=2)}

Rate:
1. Tool Selection (0-1): Were the right tools chosen?
2. Parameter Quality (0-1): Were parameters correct and complete?
3. Result Utilization (0-1): Were tool results used effectively?

Return JSON with scores and reasoning."""
            
            tool_response = self.judge_llm.invoke([
                SystemMessage(content="Evaluate agent tool usage."),
                HumanMessage(content=tool_prompt)
            ])
            
            try:
                tool_eval = json.loads(tool_response.content)
                tool_accuracy = (tool_eval.get("tool_selection", 1.0) + 
                                tool_eval.get("parameter_quality", 1.0) + 
                                tool_eval.get("result_utilization", 1.0)) / 3
            except:
                tool_eval = {"tool_selection": 0.5, "parameter_quality": 0.5, "result_utilization": 0.5}
        else:
            tool_eval = {"tool_selection": 1.0, "parameter_quality": 1.0, "result_utilization": 1.0}
        
        # Efficiency Metrics
        total_steps = len(trajectory.steps)
        tool_steps = len(tool_calls)
        
        return {
            "task_completion": success_eval.get("task_completion", 0.0),
            "accuracy": success_eval.get("accuracy", 0.0),
            "completeness": success_eval.get("completeness", 0.0),
            "tool_accuracy": tool_accuracy,
            "tool_selection": tool_eval.get("tool_selection", 0.0),
            "parameter_quality": tool_eval.get("parameter_quality", 0.0),
            "result_utilization": tool_eval.get("result_utilization", 0.0),
            "total_steps": total_steps,
            "tool_steps": tool_steps,
            "efficiency": 1.0 / max(total_steps, 1),  # Lower steps = higher efficiency
            "success_reasoning": success_eval.get("reasoning", ""),
            "tool_reasoning": tool_eval.get("reasoning", "") if isinstance(tool_eval, dict) else str(tool_eval),
        }
    
    def evaluate_batch(self, trajectories: List[AgentTrajectory]) -> EvaluationResult:
        """Evaluate multiple trajectories"""
        
        print(f"[AgentEval] Evaluating {len(trajectories)} trajectories")
        
        all_metrics = []
        per_sample = []
        
        for traj in trajectories:
            metrics = self.evaluate_trajectory(traj)
            all_metrics.append(metrics)
            per_sample.append({
                "task": traj.task,
                **metrics
            })
        
        # Aggregate
        agg_metrics = {}
        for key in all_metrics[0].keys():
            if isinstance(all_metrics[0][key], (int, float)):
                agg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        
        return EvaluationResult(
            test_name=f"agent_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            metrics=agg_metrics,
            per_sample=per_sample,
            config={"num_trajectories": len(trajectories)}
        )


# ===========================================
# LangSmith Integration
# ===========================================

class LangSmithEvaluator:
    """LangSmith-based evaluation and tracing"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        
        if not LANGSMITH_AVAILABLE:
            raise ValueError("LangSmith not installed. Run: pip install langsmith")
        
        if not os.getenv("LANGCHAIN_API_KEY"):
            raise ValueError("LANGCHAIN_API_KEY not set in environment")
        
        self.client = Client()
        self.project_name = config.langsmith_project
    
    def create_dataset(self, name: str, test_cases: List[RAGTestCase], 
                       description: str = "") -> str:
        """Create a LangSmith dataset"""
        
        dataset = self.client.create_dataset(
            dataset_name=name,
            description=description,
        )
        
        examples = []
        for tc in test_cases:
            examples.append({
                "inputs": {"question": tc.question},
                "outputs": {
                    "answer": tc.answer,
                    "contexts": tc.contexts,
                    "ground_truth": tc.ground_truth,
                },
                "metadata": tc.metadata,
            })
        
        self.client.create_examples(
            dataset_id=dataset.id,
            examples=examples,
        )
        
        print(f"[LangSmith] Created dataset '{name}' with {len(examples)} examples")
        return dataset.id
    
    def run_evaluation(self, dataset_name: str, 
                       target_function: Callable,
                       experiment_name: str = None) -> Dict[str, Any]:
        """Run evaluation on a dataset"""
        
        experiment_name = experiment_name or f"eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        results = langsmith_evaluate(
            target_function,
            data=dataset_name,
            evaluators=[
                # Custom evaluators would go here
            ],
            experiment_prefix=experiment_name,
            metadata={"project": self.project_name},
        )
        
        print(f"[LangSmith] Evaluation complete: {experiment_name}")
        return results
    
    def trace_agent(self, name: str = None):
        """Decorator for tracing agent functions"""
        return traceable(
            name=name,
            project_name=self.project_name,
        )


# ===========================================
# Phoenix (Arize) Integration
# ===========================================

class PhoenixEvaluator:
    """Phoenix-based evaluation"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        
        if not PHOENIX_AVAILABLE:
            raise ValueError("Phoenix not installed. Run: pip install arize-phoenix")
        
        # Launch Phoenix if not running
        self.session = px.launch_app(
            endpoint=config.phoenix_endpoint,
        )
        
        # Setup evaluator model
        self.eval_model = OpenAIModel(
            model=config.judge_model if config.llm_provider == LLMProvider.OPENAI else "gpt-4o-mini",
            api_key=os.getenv("OPENAI_API_KEY"),
        )
    
    def evaluate_rag(self, test_cases: List[RAGTestCase]) -> Dict[str, Any]:
        """Evaluate RAG using Phoenix"""
        
        # Prepare data for Phoenix
        questions = [tc.question for tc in test_cases]
        answers = [tc.answer for tc in test_cases]
        contexts = [tc.contexts for tc in test_cases]
        
        # Run evaluations
        # Phoenix uses different API - this is a simplified example
        print(f"[Phoenix] Evaluating {len(test_cases)} cases")
        
        # Faithfulness
        faithfulness_results = llm_classify(
            dataframe=pd.DataFrame({
                "question": questions,
                "answer": answers,
                "contexts": contexts,
            }),
            template="""Determine if the answer is faithful to the context.
            
Question: {question}
Answer: {answer}
Context: {contexts}

Is the answer faithful? (Yes/No)""",
            model=self.eval_model,
        )
        
        # Relevancy
        relevancy_results = llm_classify(
            dataframe=pd.DataFrame({
                "question": questions,
                "answer": answers,
            }),
            template="""Rate the relevancy of the answer to the question (1-5).
            
Question: {question}
Answer: {answer}

Relevancy:""",
            model=self.eval_model,
        )
        
        return {
            "faithfulness": faithfulness_results,
            "relevancy": relevancy_results,
        }


# ===========================================
# OpenTelemetry Integration
# ===========================================

class OTelTracer:
    """OpenTelemetry tracer for custom instrumentation"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        
        if not OTEL_AVAILABLE:
            raise ValueError("OpenTelemetry not installed")
        
        # Setup provider
        provider = TracerProvider()
        
        # Add exporters
        if config.otel_endpoint:
            otlp_exporter = OTLPSpanExporter(endpoint=config.otel_endpoint)
            provider.add_span_processor(BatchSpanProcessor(otlp_exporter))
        
        # Jaeger exporter (alternative)
        jaeger_exporter = JaegerExporter(
            agent_host_name="localhost",
            agent_port=6831,
        )
        provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))
        
        trace.set_tracer_provider(provider)
        self.tracer = trace.get_tracer(__name__)
        
        # Instrument LangChain
        LangchainInstrumentor().instrument()
    
    def trace_rag_pipeline(self, name: str = "rag_pipeline"):
        """Decorator for tracing RAG pipeline"""
        def decorator(func):
            def wrapper(*args, **kwargs):
                with self.tracer.start_as_current_span(name) as span:
                    span.set_attribute("function", name)
                    start_time = time.time()
                    try:
                        result = func(*args, **kwargs)
                        span.set_attribute("success", True)
                        return result
                    except Exception as e:
                        span.set_attribute("success", False)
                        span.set_attribute("error", str(e))
                        raise
                    finally:
                        span.set_attribute("duration_ms", (time.time() - start_time) * 1000)
            return wrapper
        return decorator


# ===========================================
# A/B Testing Framework
# ===========================================

class ABTestFramework:
    """A/B testing for RAG/Agent configurations"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        self.ragas_evaluator = RAGASEvaluator(config) if RAGAS_AVAILABLE else None
        self.agent_evaluator = AgentEvaluator(config)
    
    def run_ab_test(self, 
                    test_cases: List[RAGTestCase],
                    config_a: Dict[str, Any],
                    config_b: Dict[str, Any],
                    pipeline_a: Callable,
                    pipeline_b: Callable,
                    metric: str = "faithfulness") -> Dict[str, Any]:
        """Run A/B test between two configurations"""
        
        print(f"[A/B Test] Running test: {metric}")
        print(f"  Config A: {config_a}")
        print(f"  Config B: {config_b}")
        
        # Run pipeline A
        results_a = []
        for tc in test_cases:
            answer, contexts = pipeline_a(tc.question)
            tc.answer = answer
            tc.contexts = contexts
            results_a.append(tc)
        
        # Run pipeline B
        results_b = []
        for tc in test_cases:
            answer, contexts = pipeline_b(tc.question)
            tc.answer = answer
            tc.contexts = contexts
            results_b.append(tc)
        
        # Evaluate both
        if self.ragas_evaluator:
            eval_a = self.ragas_evaluator.evaluate(results_a)
            eval_b = self.ragas_evaluator.evaluate(results_b)
            
            metric_a = eval_a.metrics.get(metric, 0)
            metric_b = eval_b.metrics.get(metric, 0)
            
            # Statistical significance (simplified)
            diff = metric_b - metric_a
            winner = "B" if diff > 0 else "A"
            significant = abs(diff) > 0.05  # 5% threshold
            
            return {
                "metric": metric,
                "config_a_score": metric_a,
                "config_b_score": metric_b,
                "difference": diff,
                "winner": winner,
                "significant": significant,
                "config_a": config_a,
                "config_b": config_b,
                "eval_a": eval_a.metrics,
                "eval_b": eval_b.metrics,
            }
        
        return {"error": "RAGAS not available"}


# ===========================================
# Production Monitoring
# ===========================================

class ProductionMonitor:
    """Production monitoring for RAG/Agent systems"""
    
    def __init__(self, config: EvalConfig):
        self.config = config
        self.metrics_history: List[Dict[str, Any]] = []
        self.alerts: List[Dict[str, Any]] = []
    
    def log_request(self, 
                    query: str,
                    answer: str,
                    contexts: List[str],
                    latency_ms: float,
                    tokens_used: Dict[str, int],
                    cost_usd: float,
                    success: bool,
                    metadata: Dict[str, Any] = None):
        """Log a production request"""
        
        record = {
            "timestamp": datetime.now().isoformat(),
            "query": query[:200],  # Truncate for privacy
            "answer_length": len(answer),
            "num_contexts": len(contexts),
            "latency_ms": latency_ms,
            "tokens_input": tokens_used.get("input", 0),
            "tokens_output": tokens_used.get("output", 0),
            "cost_usd": cost_usd,
            "success": success,
            "metadata": metadata or {},
        }
        
        self.metrics_history.append(record)
        
        # Check alerts
        self._check_alerts(record)
    
    def _check_alerts(self, record: Dict[str, Any]):
        """Check for alert conditions"""
        
        # High latency
        if record["latency_ms"] > 30000:  # 30 seconds
            self.alerts.append({
                "type": "high_latency",
                "message": f"Request latency {record['latency_ms']:.0f}ms exceeds 30s",
                "timestamp": record["timestamp"],
                "severity": "warning",
            })
        
        # High error rate (check last 100)
        recent = self.metrics_history[-100:]
        if len(recent) >= 10:
            error_rate = 1 - sum(r["success"] for r in recent) / len(recent)
            if error_rate > 0.1:  # 10% error rate
                self.alerts.append({
                    "type": "high_error_rate",
                    "message": f"Error rate {error_rate:.1%} exceeds 10%",
                    "timestamp": record["timestamp"],
                    "severity": "critical",
                })
        
        # Cost spike
        if record["cost_usd"] > 1.0:  # $1 per request
            self.alerts.append({
                "type": "high_cost",
                "message": f"Request cost ${record['cost_usd']:.2f} exceeds $1",
                "timestamp": record["timestamp"],
                "severity": "warning",
            })
    
    def get_dashboard_data(self) -> Dict[str, Any]:
        """Get data for monitoring dashboard"""
        
        if not self.metrics_history:
            return {}
        
        recent = self.metrics_history[-1000:]  # Last 1000 requests
        
        return {
            "total_requests": len(self.metrics_history),
            "recent_requests": len(recent),
            "success_rate": sum(r["success"] for r in recent) / len(recent),
            "avg_latency_ms": sum(r["latency_ms"] for r in recent) / len(recent),
            "p95_latency_ms": sorted([r["latency_ms"] for r in recent])[int(len(recent) * 0.95)],
            "total_cost_usd": sum(r["cost_usd"] for r in self.metrics_history),
            "avg_cost_usd": sum(r["cost_usd"] for r in recent) / len(recent),
            "total_tokens": sum(r["tokens_input"] + r["tokens_output"] for r in recent),
            "alerts_count": len(self.alerts),
            "recent_alerts": self.alerts[-10:],
        }
    
    def detect_drift(self, window_size: int = 100) -> Dict[str, Any]:
        """Detect distribution drift in metrics"""
        
        if len(self.metrics_history) < window_size * 2:
            return {"drift_detected": False, "reason": "Insufficient data"}
        
        recent = self.metrics_history[-window_size:]
        previous = self.metrics_history[-window_size*2:-window_size]
        
        # Compare latency distribution
        recent_latencies = [r["latency_ms"] for r in recent]
        prev_latencies = [r["latency_ms"] for r in previous]
        
        recent_avg = sum(recent_latencies) / len(recent_latencies)
        prev_avg = sum(prev_latencies) / len(prev_latencies)
        
        # Significant change (>50% increase)
        drift_detected = recent_avg > prev_avg * 1.5
        
        return {
            "drift_detected": drift_detected,
            "metric": "latency_ms",
            "recent_avg": recent_avg,
            "previous_avg": prev_avg,
            "change_pct": (recent_avg - prev_avg) / prev_avg * 100,
        }
    
    def export_metrics(self, path: str):
        """Export metrics to file"""
        with open(path, 'w') as f:
            json.dump({
                "metrics_history": self.metrics_history,
                "alerts": self.alerts,
                "exported_at": datetime.now().isoformat(),
            }, f, indent=2)


# ===========================================
# Demo
# ===========================================

def create_demo_test_cases() -> List[RAGTestCase]:
    """Create demo test cases for evaluation"""
    return [
        RAGTestCase(
            question="What is HyDE and how does it improve retrieval?",
            ground_truth="HyDE (Hypothetical Document Embeddings) generates a hypothetical answer to a query, then uses that hypothetical document's embedding for retrieval, bridging the semantic gap between short queries and long documents.",
            contexts=[
                "HyDE (Hypothetical Document Embeddings) is a zero-shot dense retrieval technique introduced by Gao et al. (2022). Instead of embedding the query directly, HyDE first prompts an LLM to generate a hypothetical document that would answer the query.",
                "This hypothetical document is then embedded and used for retrieval. The key insight is that the hypothetical document bridges the semantic gap between short queries and long documents.",
            ],
            answer="HyDE generates a hypothetical answer to the query, embeds that hypothetical document, and uses it for retrieval. This bridges the semantic gap between short queries and long documents, improving retrieval accuracy without requiring relevance labels.",
        ),
        RAGTestCase(
            question="How does cross-encoder re-ranking work?",
            ground_truth="Cross-encoders process the query and document together with full self-attention, capturing fine-grained interactions. They're used in a two-stage pipeline: fast bi-encoder retrieval followed by cross-encoder re-ranking of top candidates.",
            contexts=[
                "Cross-encoder re-ranking uses a transformer model that processes the query and document together with full self-attention. This allows the model to capture fine-grained interactions between query and document terms.",
                "Popular models include cross-encoder/ms-marco-MiniLM-L-6-v2 and BAAI/bge-reranker-base. The typical approach is to first retrieve top-K candidates with a fast bi-encoder, then re-rank the top-K with the cross-encoder for higher accuracy.",
            ],
            answer="Cross-encoder re-ranking processes queries and documents together with full attention, capturing fine-grained interactions. It's typically used in a two-stage pipeline: bi-encoder retrieves top candidates, then cross-encoder re-ranks them for better precision.",
        ),
        RAGTestCase(
            question="What are the key components of Agentic RAG?",
            ground_truth="Agentic RAG gives LLMs agency over retrieval: deciding when to retrieve, which strategy to use, iterating based on findings, and combining with tools. Key patterns include Router, Iterative, Multi-hop, and Self-correcting (Self-RAG).",
            contexts=[
                "Agentic RAG gives LLMs agency over retrieval: decides when to retrieve, which strategy to use, iterates based on findings, combines with tools.",
                "Patterns: Router, Iterative, Multi-hop, Self-correcting (Self-RAG). Self-RAG (Asai et al., 2023): generates retrieval tokens, critiques own output.",
            ],
            answer="Agentic RAG extends traditional RAG by giving the LLM agency to decide when to retrieve, choose retrieval strategies, iterate based on findings, and combine with tools. Key patterns include Router, Iterative, Multi-hop, and Self-correcting (Self-RAG).",
        ),
    ]


def run_demo():
    """Run evaluation demonstration"""
    print("📊 Starting Evaluation & Observability Demo")
    print("=" * 60)
    
    # Configuration
    config = EvalConfig(
        llm_provider=LLMProvider.GEMINI,
        chat_model="gemini-2.0-flash-exp",
        judge_model="gpt-4o-mini",
        temperature=0.0,
        enable_langsmith=False,  # Set to True if configured
        enable_phoenix=False,
        enable_otel=False,
    )
    
    # Create test cases
    test_cases = create_demo_test_cases()
    print(f"Created {len(test_cases)} test cases")
    
    # 1. RAGAS Evaluation
    if RAGAS_AVAILABLE:
        print(f"\n{'─'*60}")
        print("1. RAGAS EVALUATION")
        print(f"{'─'*60}")
        
        ragas_eval = RAGASEvaluator(config)
        result = ragas_eval.evaluate(test_cases)
        
        print(f"\nMetrics:")
        for metric, score in result.metrics.items():
            print(f"  {metric}: {score:.4f}")
        
        print(f"\nPer-sample scores:")
        for i, sample in enumerate(result.per_sample):
            print(f"  Sample {i+1}: {sample}")
    else:
        print("\n[RAGAS] Not installed. Run: pip install ragas datasets")
    
    # 2. Agent Evaluation
    print(f"\n{'─'*60}")
    print("2. AGENT EVALUATION")
    print(f"{'─'*60}")
    
    agent_eval = AgentEvaluator(config)
    
    # Create demo trajectories
    trajectories = [
        AgentTrajectory(
            task="Write a Python function for binary search",
            steps=[
                {"type": "reasoning", "content": "Need to implement binary search with proper bounds"},
                {"type": "tool_call", "tool": "python_repl", "params": {"code": "def binary_search..."}},
                {"type": "tool_result", "result": "Function created successfully"},
                {"type": "tool_call", "tool": "python_repl", "params": {"code": "test_binary_search()"}},
                {"type": "tool_result", "result": "All tests passed"},
            ],
            final_answer="Binary search function implemented and tested successfully.",
            success=True,
            ground_truth="Correct binary search implementation with tests",
        ),
        AgentTrajectory(
            task="Research RAG best practices",
            steps=[
                {"type": "tool_call", "tool": "web_search", "params": {"query": "RAG best practices 2024"}},
                {"type": "tool_result", "result": "Found 5 relevant articles"},
                {"type": "reasoning", "content": "Synthesizing findings from multiple sources"},
            ],
            final_answer="RAG best practices include: hybrid search, re-ranking, proper chunking, evaluation with RAGAS...",
            success=True,
        ),
    ]
    
    agent_result = agent_eval.evaluate_batch(trajectories)
    
    print(f"\nAggregated Metrics:")
    for metric, score in agent_result.metrics.items():
        if isinstance(score, (int, float)):
            print(f"  {metric}: {score:.4f}")
    
    # 3. Production Monitoring
    print(f"\n{'─'*60}")
    print("3. PRODUCTION MONITORING")
    print(f"{'─'*60}")
    
    monitor = ProductionMonitor(config)
    
    # Simulate production requests
    import random
    for i in range(20):
        monitor.log_request(
            query=f"User query {i}",
            answer=f"Generated answer {i} " * 50,
            contexts=[f"Context {j}" for j in range(3)],
            latency_ms=random.uniform(500, 5000),
            tokens_used={"input": random.randint(100, 1000), "output": random.randint(50, 500)},
            cost_usd=random.uniform(0.001, 0.1),
            success=random.random() > 0.05,  # 95% success
        )
    
    dashboard = monitor.get_dashboard_data()
    print(f"\nDashboard:")
    for key, value in dashboard.items():
        if key != "recent_alerts":
            print(f"  {key}: {value}")
    
    if dashboard.get("recent_alerts"):
        print(f"\nRecent Alerts:")
        for alert in dashboard["recent_alerts"]:
            print(f"  [{alert['severity']}] {alert['message']}")
    
    # Drift detection
    drift = monitor.detect_drift(window_size=10)
    print(f"\nDrift Detection: {drift}")
    
    # Export metrics
    monitor.export_metrics("demo_metrics.json")
    print(f"\nMetrics exported to demo_metrics.json")
    
    # 4. A/B Testing (if RAGAS available)
    if RAGAS_AVAILABLE:
        print(f"\n{'─'*60}")
        print("4. A/B TESTING FRAMEWORK")
        print(f"{'─'*60}")
        print("A/B test framework ready. Use ABTestFramework.run_ab_test() with two pipeline functions.")
    
    print(f"\n{'='*60}")
    print("Demo complete!")
    print("Next: Tutorial 8 - Production Deployment")


if __name__ == "__main__":
    run_demo()