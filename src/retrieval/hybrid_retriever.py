"""Hybrid retriever combining vector and keyword search."""
import logging
from typing import List, Dict, Any, Optional
from langchain.schema import Document
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)


class HybridRetriever:
    """Combines vector and BM25 retrieval with weighted scoring."""
    
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3
    ):
        """
        Initialize hybrid retriever.
        
        Args:
            vector_store: Vector store instance
            bm25_retriever: BM25 retriever instance
            vector_weight: Weight for vector search scores
            bm25_weight: Weight for BM25 scores
        """
        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        
        # Normalize weights
        total_weight = vector_weight + bm25_weight
        self.vector_weight /= total_weight
        self.bm25_weight /= total_weight
    
    def retrieve(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform hybrid retrieval.
        
        Args:
            query: Query text
            k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of relevant Document objects with combined scores
        """
        # Retrieve from both sources
        vector_results = self.vector_store.similarity_search(
            query, k=k*2, filter_metadata=filter_metadata
        )
        bm25_results = self.bm25_retriever.get_relevant_documents(
            query, k=k*2, filter_metadata=filter_metadata
        )
        
        # Create score maps
        vector_scores = {}
        for idx, doc in enumerate(vector_results):
            doc_id = id(doc)  # Use object id as identifier
            # Normalize vector scores (lower distance = higher score)
            vector_scores[doc_id] = 1.0 / (idx + 1)
        
        bm25_scores = {}
        for idx, doc in enumerate(bm25_results):
            doc_id = id(doc)
            # Normalize BM25 scores
            bm25_scores[doc_id] = 1.0 / (idx + 1)
        
        # Combine results
        all_docs = {}
        for doc in vector_results + bm25_results:
            doc_id = id(doc)
            if doc_id not in all_docs:
                all_docs[doc_id] = doc
        
        # Calculate combined scores
        scored_docs = []
        for doc_id, doc in all_docs.items():
            vector_score = vector_scores.get(doc_id, 0.0) * self.vector_weight
            bm25_score = bm25_scores.get(doc_id, 0.0) * self.bm25_weight
            combined_score = vector_score + bm25_score
            
            scored_docs.append((doc, combined_score))
        
        # Sort by combined score and return top k
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in scored_docs[:k]]

