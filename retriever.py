"""
Document retrieval system with vector embeddings.
Handles document loading, chunking, embedding, and similarity search.
"""

import os
from pathlib import Path
from typing import List, Tuple
import logging

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

try:
    import chroma as chromadb
except ImportError:
    chromadb = None

from config import RetrieverConfig


logger = logging.getLogger(__name__)


class DocumentChunker:
    """Handles document chunking and text processing."""
    
    def __init__(self, chunk_size: int = 300, chunk_overlap: int = 50):
        """
        Initialize the document chunker.
        
        Args:
            chunk_size: Target number of words per chunk
            chunk_overlap: Number of overlapping words between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def chunk_text(self, text: str, source: str = "unknown") -> List[dict]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            source: Source document name
            
        Returns:
            List of chunk dictionaries with text and metadata
        """
        words = text.split()
        chunks = []
        
        for i in range(0, len(words), self.chunk_size - self.chunk_overlap):
            chunk_words = words[i : i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            
            if len(chunk_text.strip()) > 50:  # Skip very small chunks
                chunks.append({
                    "text": chunk_text,
                    "source": source,
                    "chunk_id": len(chunks),
                    "word_count": len(chunk_words)
                })
        
        return chunks
    
    def load_documents(self, documents_dir: str) -> List[dict]:
        """
        Load and chunk all documents from a directory.
        
        Args:
            documents_dir: Path to directory containing .txt files
            
        Returns:
            List of all chunks from all documents
        """
        all_chunks = []
        
        doc_path = Path(documents_dir)
        if not doc_path.exists():
            logger.warning(f"Documents directory not found: {documents_dir}")
            return all_chunks
        
        for file_path in sorted(doc_path.glob("*.txt")):
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    text = f.read()
                
                chunks = self.chunk_text(text, source=file_path.stem)
                all_chunks.extend(chunks)
                logger.info(f"Loaded {len(chunks)} chunks from {file_path.name}")
            
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
        
        return all_chunks


class VectorStore:
    """Abstract vector store interface."""
    
    def add_documents(self, chunks: List[dict]):
        raise NotImplementedError
    
    def search(self, query: str, top_k: int) -> List[Tuple[str, float]]:
        raise NotImplementedError


class ChromaVectorStore(VectorStore):
    """Vector store using Chroma (lightweight, no DB required)."""
    
    def __init__(self, embedding_model: str, persist_dir: str = "data/vector_db"):
        """
        Initialize Chroma vector store.
        
        Args:
            embedding_model: Name of SentenceTransformers model
            persist_dir: Directory to persist embeddings
        """
        if not SentenceTransformer:
            raise ImportError("sentence-transformers not installed. Install with: pip install sentence-transformers")
        
        self.embedding_model = SentenceTransformer(embedding_model)
        self.persist_dir = persist_dir
        self.documents = []  # Store original text
        self.embeddings = []  # Store embeddings
        self.metadata = []  # Store metadata
    
    def add_documents(self, chunks: List[dict]):
        """
        Add documents to the vector store.
        
        Args:
            chunks: List of document chunks with 'text' and metadata
        """
        texts = [chunk["text"] for chunk in chunks]
        
        # Generate embeddings
        embeddings = self.embedding_model.encode(texts, show_progress_bar=True)
        
        self.documents.extend(texts)
        self.embeddings.extend(embeddings)
        self.metadata.extend(chunks)
        
        logger.info(f"Added {len(chunks)} chunks to vector store")
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """
        Search for similar documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of (document_text, similarity_score) tuples
        """
        if not self.documents:
            logger.warning("Vector store is empty")
            return []
        
        # Encode query
        query_embedding = self.embedding_model.encode(query)
        
        # Compute similarities (using cosine similarity)
        import numpy as np
        embeddings_array = np.array(self.embeddings)
        similarities = np.dot(embeddings_array, query_embedding) / (
            np.linalg.norm(embeddings_array, axis=1) * np.linalg.norm(query_embedding)
        )
        
        # Get top-k
        top_indices = np.argsort(similarities)[-top_k:][::-1]
        
        results = [
            (self.documents[i], float(similarities[i]))
            for i in top_indices
        ]
        
        return results


class Retriever:
    """Main retrieval interface."""
    
    def __init__(self, config: RetrieverConfig = None):
        """
        Initialize the retriever.
        
        Args:
            config: RetrieverConfig object
        """
        if config is None:
            config = RetrieverConfig()
        
        self.config = config
        
        # Initialize chunker
        self.chunker = DocumentChunker(
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap
        )
        
        # Initialize vector store
        if config.vector_store_type == "chroma":
            self.vector_store = ChromaVectorStore(
                embedding_model=config.embedding_model,
                persist_dir=config.vector_db_path
            )
        else:
            raise ValueError(f"Unknown vector store type: {config.vector_store_type}")
        
        self._is_initialized = False
    
    def initialize(self, force_reload: bool = False):
        """
        Load and index documents.
        
        Args:
            force_reload: If True, reload documents even if already loaded
        """
        if self._is_initialized and not force_reload:
            return
        
        # Load documents from directory
        chunks = self.chunker.load_documents(self.config.documents_dir)
        
        if chunks:
            self.vector_store.add_documents(chunks)
            self._is_initialized = True
            logger.info(f"Retriever initialized with {len(chunks)} chunks")
        else:
            logger.warning("No documents found. Retriever may not work properly.")
    
    def retrieve(self, query: str, top_k: int = None) -> List[str]:
        """
        Retrieve top-k relevant documents for a query.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve (uses config default if None)
            
        Returns:
            List of relevant document chunks
        """
        if not self._is_initialized:
            self.initialize()
        
        if top_k is None:
            top_k = self.config.top_k
        
        results = self.vector_store.search(query, top_k=top_k)
        
        # Filter by similarity threshold
        documents = [
            doc for doc, score in results
            if score >= self.config.similarity_threshold
        ]
        
        return documents
    
    def retrieve_with_scores(self, query: str, top_k: int = None) -> List[Tuple[str, float]]:
        """
        Retrieve documents with similarity scores.
        
        Args:
            query: User query
            top_k: Number of documents to retrieve
            
        Returns:
            List of (document, score) tuples
        """
        if not self._is_initialized:
            self.initialize()
        
        if top_k is None:
            top_k = self.config.top_k
        
        results = self.vector_store.search(query, top_k=top_k)
        
        return [
            (doc, score) for doc, score in results
            if score >= self.config.similarity_threshold
        ]
