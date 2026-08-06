# Key Research Papers

Foundational papers for RAG, Agentic AI, and LLM systems. All concepts in OneStop-AI-Suite are grounded in these works.

---

## Retrieval-Augmented Generation (RAG)

### Foundational
1. **Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks** (Lewis et al., 2020)
   - **Link**: https://arxiv.org/abs/2005.11401
   - **Key Contribution**: Original RAG architecture combining retrieval with generation
   - **Used In**: Tutorial 2 (RAG Basics), Tutorial 3 (Advanced RAG)

2. **Improving Language Models by Retrieving from Trillions of Tokens** (Borgeaud et al., 2022)
   - **Link**: https://arxiv.org/abs/2112.04426
   - **Key Contribution**: Massive-scale retrieval for language modeling (RETRO)

### Advanced Retrieval Techniques

3. **Precise Zero-Shot Dense Retrieval without Relevance Labels** (Gao et al., 2022) - **HyDE**
   - **Link**: https://arxiv.org/abs/2212.10496
   - **Key Contribution**: Generate hypothetical documents for better retrieval
   - **Used In**: Tutorial 3 (Advanced RAG), Tutorial 5 (Agentic RAG)

4. **Cross-Encoders for Passage Re-ranking** (Nogueira & Cho, 2019)
   - **Link**: https://arxiv.org/abs/1901.04085
   - **Key Contribution**: Cross-attention for precise relevance scoring
   - **Used In**: Tutorial 3 (Advanced RAG)

5. **Query2Doc: Large Language Models as Query Expanders** (Wang et al., 2023)
   - **Link**: https://arxiv.org/abs/2303.07678
   - **Key Contribution**: LLM-generated pseudo-documents for query expansion
   - **Used In**: Tutorial 3 (Advanced RAG)

6. **Corrective Retrieval Augmented Generation** (Yan et al., 2024) - **CRAG**
   - **Link**: https://arxiv.org/abs/2401.15884
   - **Key Contribution**: Self-correction for retrieval errors

### RAG Evaluation

7. **RAGAS: Automated Evaluation of Retrieval Augmented Generation** (Es et al., 2023)
   - **Link**: https://arxiv.org/abs/2309.15217
   - **Key Contribution**: Reference-free evaluation metrics using LLM-as-judge
   - **Used In**: Tutorial 7 (Evaluation)

---

## Agentic AI & Reasoning

### Core Reasoning Patterns

8. **Chain-of-Thought Prompting Elicits Reasoning in Large Language Models** (Wei et al., 2022)
   - **Link**: https://arxiv.org/abs/2201.11903
   - **Key Contribution**: Step-by-step reasoning improves performance
   - **Used In**: Tutorial 4 (Agentic AI)

9. **ReAct: Synergizing Reasoning and Acting in Language Models** (Yao et al., 2022)
   - **Link**: https://arxiv.org/abs/2210.03629
   - **Key Contribution**: Interleave reasoning with tool use
   - **Used In**: Tutorial 4 (Agentic AI), Tutorial 5 (Agentic RAG)

10. **Tree of Thoughts: Deliberate Problem Solving with Large Language Models** (Yao et al., 2023)
    - **Link**: https://arxiv.org/abs/2305.10601
    - **Key Contribution**: Explore multiple reasoning paths with backtracking
    - **Used In**: Tutorial 4 (Agentic AI)

11. **Plan-and-Solve Prompting: Improving Zero-Shot Chain-of-Thought Reasoning** (Wang et al., 2023)
    - **Link**: https://arxiv.org/abs/2305.04091
    - **Key Contribution**: Explicit planning before solving
    - **Used In**: Tutorial 4 (Agentic AI)

### Self-Reflection & Improvement

12. **Reflexion: Language Agents with Verbal Reinforcement Learning** (Shinn et al., 2023)
    - **Link**: https://arxiv.org/abs/2303.11366
    - **Key Contribution**: Verbal self-reflection for agent improvement
    - **Used In**: Tutorial 5 (Agentic RAG), Tutorial 7 (Evaluation)

13. **Self-RAG: Learning to Retrieve, Generate, and Critique through Self-Reflection** (Asai et al., 2023)
    - **Link**: https://arxiv.org/abs/2310.11511
    - **Key Contribution**: End-to-end self-correcting RAG
    - **Used In**: Tutorial 5 (Agentic RAG)

### Multi-Agent Systems

14. **Generative Agents: Interactive Simulacra of Human Behavior** (Park et al., 2023)
    - **Link**: https://arxiv.org/abs/2304.03442
    - **Key Contribution**: Agents with memory, planning, reflection in simulated environments
    - **Used In**: Tutorial 6 (Multi-Agent Systems)

15. **AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation** (Wu et al., 2023)
    - **Link**: https://arxiv.org/abs/2308.08155
    - **Key Contribution**: Framework for multi-agent conversations
    - **Used In**: Tutorial 6 (Multi-Agent Systems)

16. **MetaGPT: Meta Programming for A Multi-Agent Collaborative Framework** (Hong et al., 2023)
    - **Link**: https://arxiv.org/abs/2308.00352
    - **Key Contribution**: Software development with specialized agents

17. **Communicative Agents for Software Development** (Qian et al., 2023) - **ChatDev**
    - **Link**: https://arxiv.org/abs/2307.07924
    - **Key Contribution**: Multi-agent software development simulation

### Agent Evaluation

18. **AgentBench: Evaluating LLMs as Agents** (Liu et al., 2023)
    - **Link**: https://arxiv.org/abs/2308.03688
    - **Key Contribution**: Comprehensive benchmark for agent capabilities
    - **Used In**: Tutorial 7 (Evaluation)

---

## LLM Training & Architecture (Karpathy References)

19. **Attention Is All You Need** (Vaswani et al., 2017)
    - **Link**: https://arxiv.org/abs/1706.03762
    - **Key Contribution**: Transformer architecture
    - **Karpathy Coverage**: "Zero to Hero" Lecture 6, "State of GPT"

20. **Language Models are Few-Shot Learners** (Brown et al., 2020) - **GPT-3**
    - **Link**: https://arxiv.org/abs/2005.14165
    - **Key Contribution**: In-context learning at scale

21. **Training Compute-Optimal Large Language Models** (Hoffmann et al., 2022) - **Chinchilla**
    - **Link**: https://arxiv.org/abs/2203.15556
    - **Key Contribution**: Optimal scaling laws for LLM training
    - **Karpathy Coverage**: "State of GPT" talk

22. **Constitutional AI: Harmlessness from AI Feedback** (Bai et al., 2022)
    - **Link**: https://arxiv.org/abs/2212.08073
    - **Key Contribution**: RL from AI feedback (RLAIF)

---

## Vector Databases & Embeddings

23. **Approximate Nearest Neighbor Search with FAISS** (Johnson et al., 2017)
    - **Link**: https://arxiv.org/abs/1702.08734
    - **Key Contribution**: Efficient similarity search at scale

24. **Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks** (Reimers & Gurevych, 2019)
    - **Link**: https://arxiv.org/abs/1908.10084
    - **Key Contribution**: Sentence-level embeddings for semantic search

25. **E5: Text Embeddings by Weakly-Supervised Contrastive Learning** (Wang et al., 2022)
    - **Link**: https://arxiv.org/abs/2212.03533
    - **Key Contribution**: Strong general-purpose embeddings

---

## LLM-as-Judge & Evaluation

26. **Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena** (Zheng et al., 2023)
    - **Link**: https://arxiv.org/abs/2306.05685
    - **Key Contribution**: Framework for LLM-based evaluation
    - **Used In**: Tutorial 7 (Evaluation)

27. **Self-Consistency Improves Chain of Thought Reasoning** (Wang et al., 2022)
    - **Link**: https://arxiv.org/abs/2203.11171
    - **Key Contribution**: Multiple reasoning paths for robust answers

---

## Reading Priority for OneStop-AI-Suite

### Essential (Read First)
1. Lewis et al. (2020) - RAG Original
2. Yao et al. (2022) - ReAct
3. Gao et al. (2022) - HyDE
4. Asai et al. (2023) - Self-RAG
5. Es et al. (2023) - RAGAS

### Highly Recommended
6. Wei et al. (2022) - Chain-of-Thought
7. Park et al. (2023) - Generative Agents
8. Nogueira & Cho (2019) - Cross-Encoder Re-ranking
9. Zheng et al. (2023) - LLM-as-Judge
10. Shinn et al. (2023) - Reflexion

### Deep Dive (Advanced)
11. Vaswani et al. (2017) - Attention
12. Hoffmann et al. (2022) - Chinchilla Scaling Laws
13. Yao et al. (2023) - Tree of Thoughts
14. Wu et al. (2023) - AutoGen
15. Hong et al. (2023) - MetaGPT

---

## How to Use These References

Each tutorial in OneStop-AI-Suite includes a "References" section linking to the relevant papers. The implementations directly follow the methodologies described in these papers:

- **Tutorial 3 (Advanced RAG)** → HyDE (Gao et al.), Cross-Encoder (Nogueira & Cho), Multi-query (Wang et al.)
- **Tutorial 4 (Agentic AI)** → ReAct (Yao et al.), CoT (Wei et al.), ToT (Yao et al.)
- **Tutorial 5 (Agentic RAG)** → Self-RAG (Asai et al.), Reflexion (Shinn et al.)
- **Tutorial 6 (Multi-Agent)** → Generative Agents (Park et al.), AutoGen (Wu et al.)
- **Tutorial 7 (Evaluation)** → RAGAS (Es et al.), AgentBench (Liu et al.), LLM-as-Judge (Zheng et al.)