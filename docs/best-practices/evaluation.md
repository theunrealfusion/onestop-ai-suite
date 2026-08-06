# Evaluation Best Practices

Best practices for evaluating RAG and agentic AI systems effectively.

---

## Evaluation Strategy

### Multi-Level Evaluation

| Level | Purpose | Frequency | Metrics |
|-------|---------|-----------|---------|
| **Unit** | Component correctness | Every PR | Tool accuracy, retrieval precision |
| **Integration** | Pipeline coherence | Nightly | End-to-end faithfulness, latency |
| **Regression** | Prevent degradation | Weekly | Golden set comparison |
| **A/B Test** | Compare configs | Per experiment | Statistical significance |
| **Production** | Real-world quality | Continuous | User feedback, implicit signals |

### Test Dataset Design

**Golden Set Requirements:**
- 100-500 diverse questions
- Cover all query types (factual, analytical, creative, comparative)
- Include edge cases (no answer, ambiguous, multi-hop)
- Ground truth answers with sources
- Version controlled with code

**Question Categories:**
```python
TEST_CATEGORIES = {
    "factual": ["What is X?", "When did Y happen?"],
    "analytical": ["Compare A and B", "Why did X happen?"],
    "creative": ["Write a poem about X", "Design a system for Y"],
    "multi_hop": ["How does X affect Y through Z?"],
    "ambiguous": ["Tell me about Apple"],  # Company or fruit?
    "no_answer": ["What is the color of Tuesday?"],
    "temporal": ["What was the stock price in 2020?"],
    "numerical": ["Calculate 15% of 2450"],
}
```

---

## RAG Evaluation (RAGAS)

### Core Metrics

| Metric | Description | Target | Implementation |
|--------|-------------|--------|----------------|
| **Faithfulness** | Answer grounded in context | >0.8 | LLM checks each claim |
| **Answer Relevancy** | Answer addresses question | >0.8 | LLM judges relevance |
| **Context Precision** | Relevant chunks ranked high | >0.7 | LLM ranks relevance |
| **Context Recall** | All relevant context retrieved | >0.7 | LLM checks coverage |
| **Context Relevancy** | Retrieved chunks relevant | >0.7 | LLM filters noise |

### Running RAGAS

```python
from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
    context_relevancy,
    answer_correctness  # Requires ground truth
)
from datasets import Dataset

# Prepare data
data = {
    "question": [...],
    "answer": [...],
    "contexts": [...],  # List of lists
    "ground_truth": [...],  # Optional
}

dataset = Dataset.from_dict(data)

result = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
        context_relevancy,
    ],
    llm=your_judge_llm,  # GPT-4 or similar
    embeddings=your_embeddings,
)

print(result)  # DataFrame with scores
```

### Custom Metrics

```python
from ragas.metrics.base import MetricWithLLM
from ragas.metrics.critique import harmfulness

# Custom citation accuracy
class CitationAccuracy(MetricWithLLM):
    name = "citation_accuracy"
    
    def _score(self, row):
        prompt = f"""Check if all claims in the answer have valid citations.
        Answer: {row['answer']}
        Contexts: {row['contexts']}
        Return 1 if all cited, 0 if any uncited claim."""
        return self.llm.generate(prompt)
```

---

## Agent Evaluation

### Trajectory Metrics

```python
@dataclass
class TrajectoryMetrics:
    task_success: bool          # Completed correctly
    accuracy: float             # Factual correctness (0-1)
    completeness: float         # Addressed all aspects (0-1)
    tool_accuracy: float        # Right tools, right params (0-1)
    planning_quality: float     # Coherent, complete plan (0-1)
    efficiency: float           # Steps vs optimal (0-1)
    self_correction_rate: float # Fixed own errors (0-1)
    cost_usd: float             # Total cost
    latency_ms: int             # Total time
```

### Evaluation Prompt

```python
AGENT_EVAL_PROMPT = """Evaluate this agent trajectory:

Task: {task}
Steps: {steps}
Final Answer: {answer}
Ground Truth: {ground_truth}

Score each (0-1):
1. task_success: Completed the requested task?
2. accuracy: Factually correct?
3. completeness: All aspects addressed?
4. tool_selection: Right tools chosen?
5. param_quality: Correct parameters?
6. result_use: Tool results used effectively?
7. planning: Coherent step sequence?
8. efficiency: Minimal necessary steps?

Return JSON with scores and reasoning."""
```

### Benchmark Suites

Run standard benchmarks:
- **AgentBench**: https://github.com/THUDM/AgentBench
- **ToolBench**: https://github.com/OpenBMB/ToolBench
- **APIBench**: https://github.com/AlibabaResearch/API-Bank

---

## A/B Testing Framework

### Experiment Design

```python
@dataclass
class ABExperiment:
    name: str
    hypothesis: str
    metric: str
    control_config: Dict
    treatment_config: Dict
    sample_size: int
    min_effect_size: float  # e.g., 0.05 for 5% improvement
    significance_level: float = 0.05
    power: float = 0.8
```

### Statistical Testing

```python
from scipy import stats
import numpy as np

def analyze_ab_test(control_scores: List[float], treatment_scores: List[float]) -> Dict:
    # T-test
    t_stat, p_value = stats.ttest_ind(treatment_scores, control_scores)
    
    # Effect size (Cohen's d)
    pooled_std = np.sqrt((np.var(control_scores) + np.var(treatment_scores)) / 2)
    cohens_d = (np.mean(treatment_scores) - np.mean(control_scores)) / pooled_std
    
    # Confidence interval
    diff = np.mean(treatment_scores) - np.mean(control_scores)
    se = pooled_std * np.sqrt(1/len(control_scores) + 1/len(treatment_scores))
    ci = (diff - 1.96*se, diff + 1.96*se)
    
    return {
        "p_value": p_value,
        "significant": p_value < 0.05,
        "effect_size": cohens_d,
        "mean_diff": diff,
        "ci_95": ci,
        "recommendation": "launch" if p_value < 0.05 and cohens_d > 0.2 else "don't launch"
    }
```

### Minimum Sample Size

```python
def calculate_sample_size(baseline: float, min_detectable_effect: float, 
                          alpha: float = 0.05, power: float = 0.8) -> int:
    """Calculate required sample size per group."""
    from statsmodels.stats.power import TTestIndPower
    
    effect_size = min_detectable_effect / np.sqrt(baseline * (1 - baseline))
    analysis = TTestIndPower()
    return int(analysis.solve_power(
        effect_size=effect_size,
        alpha=alpha,
        power=power,
        ratio=1.0,
        alternative='two-sided'
    ))
```

---

## Production Monitoring

### Golden Signals for AI Systems

| Signal | Metric | Alert Threshold |
|--------|--------|-----------------|
| **Latency** | P50, P95, P99 | P99 > 30s |
| **Traffic** | Req/sec, concurrent | > capacity * 0.8 |
| **Errors** | Error rate, types | > 1% |
| **Saturation** | CPU, GPU, Memory | > 80% |
| **Quality** | Faithfulness, Relevancy | < 0.7 |
| **Cost** | $/request, $/day | > budget * 1.2 |

### Drift Detection

```python
class DriftDetector:
    def __init__(self, window_size: int = 1000):
        self.window_size = window_size
        self.reference_distribution = None
    
    def update_reference(self, metrics: List[float]):
        self.reference_distribution = {
            "mean": np.mean(metrics),
            "std": np.std(metrics),
            "quantiles": np.percentile(metrics, [25, 50, 75, 95])
        }
    
    def detect(self, current_metrics: List[float]) -> Dict:
        if not self.reference_distribution:
            return {"drift": False, "reason": "No reference"}
        
        current_mean = np.mean(current_metrics)
        ref_mean = self.reference_distribution["mean"]
        ref_std = self.reference_distribution["std"]
        
        # Z-score test
        z_score = abs(current_mean - ref_mean) / (ref_std / np.sqrt(len(current_metrics)))
        drift = z_score > 3  # 3-sigma rule
        
        # KS test for distribution shift
        ks_stat, ks_p = stats.ks_2samp(
            current_metrics, 
            self.reference_samples
        )
        
        return {
            "drift": drift or ks_p < 0.01,
            "z_score": z_score,
            "ks_statistic": ks_stat,
            "ks_p_value": ks_p,
            "current_mean": current_mean,
            "reference_mean": ref_mean
        }
```

### Cost Tracking

```python
@dataclass
class CostTracker:
    input_tokens: int = 0
    output_tokens: int = 0
    total_cost: float = 0.0
    by_model: Dict[str, float] = field(default_factory=dict)
    by_operation: Dict[str, float] = field(default_factory=dict)
    
    def add(self, model: str, operation: str, 
            input_tokens: int, output_tokens: int):
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        
        cost = calculate_cost(model, input_tokens, output_tokens)
        self.total_cost += cost
        self.by_model[model] = self.by_model.get(model, 0) + cost
        self.by_operation[operation] = self.by_operation.get(operation, 0) + cost
    
    def daily_report(self) -> Dict:
        return {
            "total_cost": self.total_cost,
            "by_model": self.by_model,
            "by_operation": self.by_operation,
            "cost_per_request": self.total_cost / max(1, self.request_count)
        }
```

---

## Continuous Evaluation Pipeline

### CI/CD Integration

```yaml
# .github/workflows/eval.yml
name: Evaluation

on:
  push:
    branches: [main]
  schedule:
    - cron: '0 2 * * *'  # Daily at 2 AM

jobs:
  evaluate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      
      - name: Run RAGAS Evaluation
        run: |
          python -m pytest tests/evaluation/test_ragas.py -v
          
      - name: Run Agent Evaluation
        run: |
          python -m pytest tests/evaluation/test_agents.py -v
          
      - name: Compare with Baseline
        run: |
          python scripts/compare_metrics.py --baseline main --current HEAD
          
      - name: Comment PR
        if: github.event_name == 'pull_request'
        uses: actions/github-script@v7
        with:
          script: |
            // Post evaluation results as PR comment
```

### Alerting Rules

```yaml
# prometheus/alerts.yml
groups:
- name: ai-quality
  rules:
  - alert: FaithfulnessDrop
    expr: ragas_faithfulness < 0.7
    for: 5m
    labels:
      severity: critical
    annotations:
      summary: "RAG faithfulness dropped below 0.7"
      
  - alert: HighErrorRate
    expr: rate(http_requests_total{status=~"5.."}[5m]) > 0.05
    for: 2m
    labels:
      severity: critical
      
  - alert: CostSpike
    expr: rate(ai_cost_usd_total[1h]) > 100
    for: 10m
    labels:
      severity: warning
```

---

## Evaluation Checklist

- [ ] Golden test set created (100+ questions)
- [ ] RAGAS metrics configured
- [ ] Agent trajectory evaluation implemented
- [ ] A/B testing framework ready
- [ ] Production monitoring dashboards
- [ ] Drift detection configured
- [ ] Cost tracking implemented
- [ ] CI/CD evaluation pipeline
- [ ] Alerting rules defined
- [ ] Monthly human review scheduled
- [ ] Regression detection automated
- [ ] Documentation of evaluation process