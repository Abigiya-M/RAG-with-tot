#!/usr/bin/env python3
"""
Example usage script demonstrating the RAG + ToT system.
Shows how to use the system programmatically.
"""

import logging
import sys
from pathlib import Path

# Setup path
sys.path.insert(0, str(Path(__file__).parent))

from config import config, LLMConfig, RetrieverConfig, TreeOfThoughtsConfig
from retriever import Retriever
from tot_reasoner import TreeOfThoughtReasoner


def setup_logging():
    """Configure logging."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(name)s - %(levelname)s - %(message)s"
    )


def demonstrate_retrieval():
    """Demonstrate the retrieval system."""
    print("\n" + "=" * 70)
    print("DEMONSTRATION 1: Document Retrieval")
    print("=" * 70)
    
    retriever = Retriever(config.retriever)
    retriever.initialize()
    
    query = "How do quantum computers work?"
    print(f"\nQuery: {query}")
    print("\nRetrieved documents:")
    
    results = retriever.retrieve_with_scores(query, top_k=3)
    
    for i, (doc, score) in enumerate(results, 1):
        print(f"\n[Document {i}] (Similarity: {score:.3f})")
        print(f"{doc[:200]}...")


def demonstrate_thought_generation():
    """Demonstrate thought generation."""
    print("\n" + "=" * 70)
    print("DEMONSTRATION 2: Thought Generation")
    print("=" * 70)
    
    retriever = Retriever(config.retriever)
    retriever.initialize()
    
    reasoner = TreeOfThoughtReasoner(
        llm_config=config.llm,
        tot_config=config.tot,
        retriever=retriever
    )
    
    query = "What is the main difference between RNNs and Transformers?"
    print(f"\nQuery: {query}")
    print("\nRetrieving context...")
    
    retrieved_docs = retriever.retrieve(query, top_k=3)
    context = "\n\n".join(retrieved_docs)
    
    print(f"Retrieved {len(retrieved_docs)} documents\n")
    
    print("Generating candidate thoughts...")
    thoughts = reasoner._generate_thoughts(query, context)
    
    print(f"\nGenerated {len(thoughts)} candidate thoughts:\n")
    for i, thought in enumerate(thoughts, 1):
        print(f"[Thought {i}]")
        print(f"{thought.text[:300]}...")
        print()


def demonstrate_full_reasoning():
    """Demonstrate complete reasoning pipeline."""
    print("\n" + "=" * 70)
    print("DEMONSTRATION 3: Complete Reasoning Pipeline")
    print("=" * 70)
    
    retriever = Retriever(config.retriever)
    retriever.initialize()
    
    reasoner = TreeOfThoughtReasoner(
        llm_config=config.llm,
        tot_config=config.tot,
        retriever=retriever
    )
    
    queries = [
        "What is quantum entanglement and why is it important?",
        "How do transformers improve upon RNNs in NLP?",
        "What is retrieval-augmented generation and when is it useful?",
    ]
    
    for query in queries:
        print(f"\n{'─' * 70}")
        print(f"Query: {query}")
        print("─" * 70)
        
        try:
            answer, summary, confidence = reasoner.reason(query)
            
            print(f"\n{'[ANSWER]':-^70}")
            print(answer)
            
            print(f"\n{'[CONFIDENCE]':-^70}")
            print(f"{'█' * int(confidence * 20)}{'░' * (20 - int(confidence * 20))} {confidence:.1%}")
            
            print(f"\n{'[REASONING SUMMARY]':-^70}")
            print(summary)
            
            print(f"\n{'[REASONING TRACE]':-^70}")
            for step in reasoner.reasoning_trace:
                print(f"• {step}")
        
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()


def demonstrate_custom_config(api_key_available=False):
    """Demonstrate custom configuration."""
    print("\n" + "=" * 70)
    print("DEMONSTRATION 4: Custom Configuration")
    print("=" * 70)
    
    # Create custom configs
    llm_config = LLMConfig(
        model_name="gpt-4o-mini",
        temperature=0.5,  # More deterministic
        max_tokens=1500
    )
    
    tot_config = TreeOfThoughtsConfig(
        num_initial_thoughts=5,      # More candidates
        top_k_thoughts=3,            # Keep more after evaluation
        max_depth=2,                 # Allow deeper reasoning
        enable_deep_research=True
    )
    
    retriever_config = RetrieverConfig(
        top_k=7,  # Retrieve more documents
        chunk_size=250,
    )
    
    print("\nCustom Configuration:")
    print(f"  LLM Model: {llm_config.model_name}")
    print(f"  Temperature: {llm_config.temperature}")
    print(f"  Initial Thoughts: {tot_config.num_initial_thoughts}")
    print(f"  Keep Top-K: {tot_config.top_k_thoughts}")
    print(f"  Max Depth: {tot_config.max_depth}")
    print(f"  Retriever Top-K: {retriever_config.top_k}")
    
    # Use custom config (only if API key available)
    if api_key_available:
        retriever = Retriever(retriever_config)
        retriever.initialize()
        
        reasoner = TreeOfThoughtReasoner(
            llm_config=llm_config,
            tot_config=tot_config,
            retriever=retriever
        )
        
        print("\n System initialized with custom configuration")
    else:
        print("\n  Skipping reasoner initialization (requires API key)")


def main():
    """Run demonstrations."""
    setup_logging()
    
    print("\n" + "╔" + "=" * 68 + "╗")
    print("║" + " RAG + Tree of Thoughts - Usage Examples".center(68) + "║")
    print("╚" + "=" * 68 + "╝")
    
    # Check for API key
    import os
    if not os.getenv("OPENAI_API_KEY"):
        print("\n  OPENAI_API_KEY environment variable not set")
        print("Set it before running: export OPENAI_API_KEY='your-key'")
        print("\nSkipping demonstrations that require LLM...")
    
    try:
        api_key_available = bool(os.getenv("OPENAI_API_KEY"))
        
        # These don't require LLM (but custom config needs API key info)
        demonstrate_retrieval()
        demonstrate_custom_config(api_key_available=api_key_available)
        
        # These require LLM
        if api_key_available:
            demonstrate_thought_generation()
            demonstrate_full_reasoning()
        else:
            print("\n  Skipping LLM-based demonstrations")
    
    except KeyboardInterrupt:
        print("\n\nDemonstration interrupted by user")
        sys.exit(1)
    
    except Exception as e:
        print(f"\n Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
    
    print("\n" + "=" * 70)
    print("Demonstrations complete!")
    print("=" * 70)
    print("\nTo use the system interactively, run: python main.py")


if __name__ == "__main__":
    main()
