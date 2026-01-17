"""
Configuration for RAG + Tree of Thoughts system.
Centralizes all model, retrieval, and reasoning hyperparameters.
"""

import os
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

# Load environment variables from .env file if it exists
try:
    from dotenv import load_dotenv
    env_file = Path(__file__).parent / ".env"
    if env_file.exists():
        load_dotenv(env_file)
except ImportError:
    pass  # python-dotenv not installed, continue without it


@dataclass
class LLMConfig:
    """Configuration for LLM (OpenAI-compatible)."""
    
    model_name: str = "gpt-4o-mini"
    api_key: Optional[str] = None  # Will use OPENAI_API_KEY env var if None
    base_url: Optional[str] = None  # For OpenAI-compatible services
    temperature: float = 0.7
    max_tokens: int = 2000
    
    def __post_init__(self):
        """Load API key from environment if not set."""
        if self.api_key is None:
            self.api_key = os.getenv("OPENAI_API_KEY")


@dataclass
class RetrieverConfig:
    """Configuration for document retrieval."""
    
    # Vector store
    vector_store_type: str = "chroma"  # Options: "chroma" or "faiss"
    embedding_model: str = "all-MiniLM-L6-v2"  # SentenceTransformers model
    
    # Document processing
    chunk_size: int = 300  # Words per chunk
    chunk_overlap: int = 50  # Overlap between chunks
    
    # Retrieval
    top_k: int = 5  # Top-k documents to retrieve
    similarity_threshold: float = 0.3  # Minimum similarity score
    
    # Data paths
    documents_dir: str = "data/documents"
    vector_db_path: str = "data/vector_db"


@dataclass
class TreeOfThoughtsConfig:
    """Configuration for Tree of Thoughts reasoning."""
    
    # Thought generation
    num_initial_thoughts: int = 3  # Number of candidate thoughts to generate
    
    # Thought evaluation
    evaluation_temperature: float = 0.3  # Lower temp for more consistent scoring
    
    # Thought selection
    top_k_thoughts: int = 2  # Keep top-k thoughts after initial round
    
    # Deep research (iterative refinement)
    max_depth: int = 2  # Maximum number of reasoning refinement rounds
    enable_deep_research: bool = True  # Enable iterative retrieval
    refinement_threshold: float = 0.6  # Min score to expand a thought
    
    # Output
    include_reasoning_trace: bool = False  # Show full reasoning path to user


@dataclass
class SystemConfig:
    """Global system configuration."""
    
    llm: LLMConfig = None
    retriever: RetrieverConfig = None
    tot: TreeOfThoughtsConfig = None
    
    # Logging and debugging
    verbose: bool = True
    log_reasoning_steps: bool = True
    
    def __post_init__(self):
        if self.llm is None:
            self.llm = LLMConfig()
        if self.retriever is None:
            self.retriever = RetrieverConfig()
        if self.tot is None:
            self.tot = TreeOfThoughtsConfig()


# Global default configuration
config = SystemConfig()
