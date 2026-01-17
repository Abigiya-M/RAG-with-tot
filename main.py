"""
Main entry point for RAG + Tree of Thoughts Deep Research System.
Demonstrates the complete pipeline with user interaction.
"""

import sys
import logging
from pathlib import Path

from config import config, LLMConfig, RetrieverConfig, TreeOfThoughtsConfig
from retriever import Retriever
from tot_reasoner import TreeOfThoughtReasoner
from prompts import UserPrompts


# Configure logging
logging.basicConfig(
    level=logging.INFO if config.verbose else logging.WARNING,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


def initialize_system():
    """
    Initialize the RAG + ToT system.
    
    Returns:
        Tuple of (retriever, reasoner)
    """
    logger.info("Initializing RAG + Tree of Thoughts system...")
    
    # Initialize retriever
    retriever = Retriever(config=config.retriever)
    retriever.initialize()
    
    # Initialize reasoner
    reasoner = TreeOfThoughtReasoner(
        llm_config=config.llm,
        tot_config=config.tot,
        retriever=retriever
    )
    
    logger.info("System initialized successfully")
    return retriever, reasoner


def format_answer(answer: str, summary: str, confidence: float) -> str:
    """
    Format the final answer for display.
    
    Args:
        answer: Final answer text
        summary: Reasoning summary
        confidence: Confidence score (0-1)
        
    Returns:
        Formatted output string
    """
    output = f"""
╔════════════════════════════════════════════════════════════════╗
║                       FINAL ANSWER                            ║
╚════════════════════════════════════════════════════════════════╝

{answer}

Confidence: {'█' * int(confidence * 10)}{'░' * (10 - int(confidence * 10))} ({confidence:.1%})

Reasoning Approach:
{summary}
"""
    return output


def interactive_session(retriever: Retriever, reasoner: TreeOfThoughtReasoner):
    """
    Run an interactive Q&A session.
    
    Args:
        retriever: Document retriever
        reasoner: Tree of Thoughts reasoner
    """
    print(UserPrompts.welcome())
    
    while True:
        try:
            query = input(UserPrompts.query_prompt()).strip()
            
            if not query:
                continue
            
            if query.lower() in ("quit", "exit", "q"):
                print("\nGoodbye!")
                break
            
            # Run reasoning
            print(UserPrompts.processing())
            answer, summary, confidence = reasoner.reason(query)
            
            # Display results
            print(format_answer(answer, summary, confidence))
            
            # Show reasoning trace if enabled
            if config.log_reasoning_steps:
                print("\n[Reasoning Trace]")
                for i, step in enumerate(reasoner.reasoning_trace, 1):
                    print(f"  {i}. {step}")
        
        except KeyboardInterrupt:
            print("\n\nSession interrupted. Goodbye!")
            break
        
        except Exception as e:
            logger.error(f"Error during reasoning: {e}")
            print(f"\nError: {e}")
            print("Please try again with a different question.\n")


def single_query_session(query: str, retriever: Retriever, reasoner: TreeOfThoughtReasoner):
    """
    Process a single query and exit.
    
    Args:
        query: User query
        retriever: Document retriever
        reasoner: Tree of Thoughts reasoner
    """
    print(UserPrompts.processing())
    
    answer, summary, confidence = reasoner.reason(query)
    print(format_answer(answer, summary, confidence))
    
    if config.log_reasoning_steps:
        print("\n[Reasoning Trace]")
        for i, step in enumerate(reasoner.reasoning_trace, 1):
            print(f"  {i}. {step}")


def main():
    """Main entry point."""
    try:
        # Initialize system
        retriever, reasoner = initialize_system()
        
        # Check for command-line query
        if len(sys.argv) > 1:
            # Single query mode
            query = " ".join(sys.argv[1:])
            single_query_session(query, retriever, reasoner)
        else:
            # Interactive mode
            interactive_session(retriever, reasoner)
    
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"\nFatal error: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
