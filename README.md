# RAG + Tree of Thoughts: Deep Research System

A research-grade implementation of Retrieval-Augmented Generation (RAG) combined with the Tree of Thoughts (ToT) algorithm for structured multi-path reasoning over retrieved documents.

## Overview

This project demonstrates how to implement **transparent, multi-path reasoning** that goes beyond simple chain-of-thought approaches. Rather than following a single reasoning path, the system explicitly generates multiple candidate reasoning paths, evaluates them systematically, and refines the best path using iterative retrieval.

### Key Characteristics

- **Explicit ToT Logic**: Reasoning steps (thought generation, evaluation, selection, expansion) are visible in code, not hidden in prompts
- **Multi-Path Exploration**: Generates N independent reasoning candidates, evaluates each, and selects the best
- **Deep Research**: Iteratively retrieves additional evidence to strengthen the best reasoning path
- **Grounded Answers**: Final answers are grounded in retrieved evidence with explicit confidence scores
- **Production-Ready**: Clean, modular architecture suitable for extension and deployment

## What is RAG?

**Retrieval-Augmented Generation** combines information retrieval with generative AI:

1. **Retrieval**: Given a user query, retrieve relevant documents from a knowledge base using semantic similarity
2. **Augmentation**: Include retrieved documents as context for the language model
3. **Generation**: Generate response based on both query and retrieved context

Benefits:
- Grounds responses in factual knowledge
- Reduces hallucination compared to pure generation
- Enables systems to leverage external knowledge bases
- Supports updatable knowledge without model retraining

## What is Tree of Thoughts?

**Tree of Thoughts (ToT)** is a reasoning framework that explores multiple reasoning paths simultaneously:

### Traditional Approach (Chain-of-Thought)
```
Query → Single reasoning path → Answer
```

### Tree of Thoughts Approach
```
Query → [Reasoning Path 1]
      → [Reasoning Path 2] → Evaluation & Selection → Answer
      → [Reasoning Path 3]
```

Key advantages:
- Explores multiple perspectives and approaches
- Evaluates quality of reasoning, not just outputs
- Identifies and addresses reasoning gaps
- More robust to reasoning errors in individual paths

## Architecture

### Core Components

#### 1. **Retriever** (`retriever.py`)
Handles document ingestion, chunking, embedding, and semantic search.

- **DocumentChunker**: Splits documents into overlapping chunks
- **VectorStore**: Manages embeddings using SentenceTransformers
- **Retriever**: Main interface for document retrieval

#### 2. **Tree of Thoughts Reasoner** (`tot_reasoner.py`)
Implements the multi-path reasoning algorithm.

Key functions:
- `generate_thoughts()`: Create N candidate reasoning paths
- `evaluate_thoughts()`: Score each thought on relevance, coherence, grounding
- `select_best_thoughts()`: Prune weak reasoning paths
- `expand_thought()`: Refine best path with additional retrieval (Deep Research)
- `generate_final_answer()`: Produce grounded final answer

#### 3. **LLM Interface** (`tot_reasoner.py`)
Abstraction for OpenAI-compatible language models, allowing easy model swapping.

#### 4. **Configuration** (`config.py`)
Centralized configuration for:
- LLM settings (model, temperature, max tokens)
- Retrieval settings (embedding model, chunk size, top-k)
- ToT settings (number of thoughts, depth, thresholds)

#### 5. **Prompts** (`prompts.py`)
All system prompts organized by reasoning stage:
- Thought generation
- Thought evaluation
- Thought expansion
- Final answer generation
- Reasoning summary

### Data Structure

```
/data
  /documents/           # Knowledge base (text files)
  /vector_db/          # Persisted embeddings (optional)
```

## Reasoning Pipeline

### Step 1: Retrieval
```python
retrieved_docs = retriever.retrieve(user_query, top_k=5)
context = concatenate(retrieved_docs)
```

### Step 2: Thought Generation
```python
thoughts = reasoner.generate_thoughts(query, context)
# Returns: [Thought 1, Thought 2, Thought 3, ...]
```

### Step 3: Thought Evaluation
```python
for thought in thoughts:
    scores = evaluate(thought, query, context)
    # Scores: relevance, coherence, grounding
```

### Step 4: Selection
```python
best_thoughts = select_top_k(thoughts, k=2)
```

### Step 5: Deep Research (Iterative Refinement)
```python
for best_thought in best_thoughts:
    # Identify gaps
    gaps = identify_gaps(best_thought, context)
    
    # If gaps exist, refine query and retrieve more evidence
    refined_query = refine_query(query, gaps)
    new_context = retriever.retrieve(refined_query)
    
    # Expand thought with new evidence
    expanded_thought = expand_thought(best_thought, new_context)
    
    # Re-evaluate
    expanded_thought.score = evaluate(expanded_thought, query, new_context)
```

### Step 6: Answer Generation
```python
final_answer = generate_answer(best_thought, context)
reasoning_summary = generate_summary(thoughts, best_thought)
```

## How Deep Research Works

Deep Research achieves iterative reasoning through:

1. **Gap Identification**: For the best thought, identify missing information or weak assumptions
2. **Query Refinement**: Generate a more specific query targeting the identified gaps
3. **Retrieval**: Retrieve documents using the refined query
4. **Thought Expansion**: Incorporate new evidence into the reasoning
5. **Re-evaluation**: Score the expanded thought
6. **Iteration**: Repeat if score improves and depth limit not reached

This creates a **feedback loop** where reasoning quality guides further information retrieval.

## Why This Differs from Chain-of-Thought

| Aspect | Chain-of-Thought | Tree of Thoughts |
|--------|-----------------|-----------------|
| **Reasoning Paths** | Single linear path | Multiple parallel paths |
| **Exploration** | Fixed sequence | Adaptive exploration |
| **Quality Assessment** | Implicit in prompt | Explicit evaluation function |
| **Error Handling** | No recovery | Can prune weak paths |
| **Information Gaps** | Not explicitly addressed | Explicitly identified and addressed |
| **Reasoning Trace** | Hidden in model | Visible in code |

## Configuration

### LLM Configuration
```python
config.llm.model_name = "gpt-4o-mini"  # or any OpenAI-compatible model
config.llm.temperature = 0.7
config.llm.max_tokens = 2000
```

### Retriever Configuration
```python
config.retriever.embedding_model = "all-MiniLM-L6-v2"
config.retriever.chunk_size = 300  # words
config.retriever.top_k = 5
```

### ToT Configuration
```python
config.tot.num_initial_thoughts = 3      # Candidate paths
config.tot.top_k_thoughts = 2            # Keep after evaluation
config.tot.max_depth = 2                 # Max refinement iterations
config.tot.enable_deep_research = True   # Enable iterative retrieval
```

## Usage

### Installation
```bash
pip install openai sentence-transformers numpy
```

### Interactive Mode
```bash
python main.py
```

### Single Query Mode
```bash
python main.py "What is quantum entanglement?"
```

### Programmatic Use
```python
from config import config
from retriever import Retriever
from tot_reasoner import TreeOfThoughtReasoner

# Initialize
retriever = Retriever(config.retriever)
retriever.initialize()

reasoner = TreeOfThoughtReasoner(
    llm_config=config.llm,
    tot_config=config.tot,
    retriever=retriever
)

# Run reasoning
answer, summary, confidence = reasoner.reason("Your question here")
print(f"Answer: {answer}")
print(f"Confidence: {confidence:.1%}")
print(f"Summary:\n{summary}")
```

## Project Structure

```
/rag_tot_project/
├── main.py                      # Entry point
├── retriever.py                 # Document retrieval
├── tot_reasoner.py              # Tree of Thoughts (core)
├── prompts.py                   # All prompts
├── config.py                    # Configuration
├── data/
│   ├── documents/               # Knowledge base
│   │   ├── quantum_computing.txt
│   │   ├── machine_learning.txt
│   │   └── nlp.txt
│   └── vector_db/              # Persisted embeddings
└── README.md                    # This file
```

## Key Design Decisions

### 1. Explicit over Implicit
- ToT reasoning is visible in code, not hidden in clever prompting
- Each step (generate, evaluate, expand) is a discrete function
- Facilitates debugging and modification

### 2. Grounding in Evidence
- Thoughts are evaluated on relevance and grounding in retrieved documents
- Final answers include supporting points from evidence
- Confidence scores based on evaluation consensus

### 3. Iterative Refinement
- Deep Research performs targeted retrieval to address reasoning gaps
- Feedback loop: reasoning quality guides information retrieval
- Stops when improvements diminish or depth limit reached

### 4. Modularity
- LLM interface abstracts model implementation
- Retriever independent of reasoner
- Prompts separated for easy modification
- Configuration centralized

## Limitations and Future Improvements

### Current Limitations
1. **Latency**: Multiple LLM calls and retrievals can be slow
   - *Solution*: Batch processing, caching, parallel evaluation

2. **Cost**: Multiple evaluations increase API costs
   - *Solution*: Local evaluation models, pruning strategies

3. **Evaluation Metrics**: Scoring based only on LLM evaluation
   - *Solution*: Multiple evaluators, human-in-the-loop validation

4. **Thought Generation**: Limited by LLM's prompt following
   - *Solution*: Structured generation, diverse prompt templates

5. **Context Window**: Limited by model's max token length
   - *Solution*: Hierarchical summarization, retrieval refinement

### Future Enhancements
- **Ensemble Evaluation**: Use multiple models to evaluate thoughts
- **Learning from Feedback**: Adapt reasoning based on user feedback
- **Domain-Specific Models**: Fine-tune on specialized domains
- **Hybrid Retrieval**: Combine semantic and keyword-based search
- **Structured Reasoning**: Incorporate formal logic and constraint satisfaction
- **Multi-Modal**: Extend to images, tables, structured data
- **Reasoning Visualization**: Interactive exploration of reasoning paths
- **Uncertainty Quantification**: Explicit probability estimates
- **Continual Learning**: Update knowledge base from conversations
- **Multi-Turn Dialogue**: Memory and context across multiple turns

## Example Usage

```
Your question: What is the relationship between attention mechanisms and transformers in NLP?

[Processing with Tree of Thoughts reasoning...]

════════════════════════════════════════════════════════════════
                      FINAL ANSWER
════════════════════════════════════════════════════════════════

Attention mechanisms are the core innovation that enables transformers. 
Transformers use multiple attention heads to allow different parts of the 
model to focus on different aspects of the input. This enables parallel 
processing across sequence positions, making transformers more efficient 
than RNNs while capturing long-range dependencies effectively.

Confidence: ██████████░░░░░░░░░░░░░░░░░░ (76.0%)

Reasoning Approach:
The system explored 3 distinct reasoning paths. The highest-scoring path 
(Score: 7.6/10) focused on the architectural relationship between attention 
and transformers...
```

## References

- Yao, S., et al. (2023). "Tree of Thoughts: Deliberate Problem Solving with Large Language Models"
- Lewis, P., et al. (2020). "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks"
- Vaswani, A., et al. (2017). "Attention is All You Need" (Transformers)

## License

This project is provided as-is for research and educational purposes.

## Contact

For questions or improvements, feel free to extend and modify the code.
