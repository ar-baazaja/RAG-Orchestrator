"""Cross-encoder re-ranker for improved relevance."""
import logging
from typing import List
from langchain.schema import Document
from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class CrossEncoderReranker:
    """Re-ranks documents using a cross-encoder model."""
    
    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize cross-encoder re-ranker.
        
        Args:
            model_name: Name of the cross-encoder model
        """
        logger.info(f"Loading cross-encoder model: {model_name}")
        self.model = CrossEncoder(model_name)
    
    def rerank(
        self,
        query: str,
        documents: List[Document],
        top_k: int = 5
    ) -> List[Document]:
        """
        Re-rank documents based on query relevance.
        
        Args:
            query: Query text
            documents: List of documents to re-rank
            top_k: Number of top documents to return
            
        Returns:
            Re-ranked list of documents
        """
        if not documents:
            return []
        
        logger.info(f"Re-ranking {len(documents)} documents")
        
        # Create query-document pairs
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Sort by score
        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        
        # Return top k
        reranked = [doc for doc, _ in scored_docs[:top_k]]
        
        logger.info(f"Re-ranking complete, returning top {len(reranked)} documents")
        return reranked

