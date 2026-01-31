"""BM25 keyword-based retriever."""
import logging
from typing import List, Dict, Any, Optional
from rank_bm25 import BM25Okapi
from langchain.schema import Document

logger = logging.getLogger(__name__)


class BM25Retriever:
    """BM25-based keyword retriever for hybrid search."""
    
    def __init__(self, documents: List[Document] = None):
        """
        Initialize BM25 retriever.
        
        Args:
            documents: Initial documents to index
        """
        self.documents: List[Document] = []
        self.bm25: BM25Okapi = None
        
        if documents:
            self.add_documents(documents)
    
    def _tokenize(self, text: str) -> List[str]:
        """Tokenize text for BM25."""
        return text.lower().split()
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the BM25 index.
        
        Args:
            documents: List of Document objects
        """
        logger.info(f"Adding {len(documents)} documents to BM25 index")
        self.documents.extend(documents)
        
        # Tokenize all documents
        tokenized_docs = [self._tokenize(doc.page_content) for doc in self.documents]
        
        # Create BM25 index
        self.bm25 = BM25Okapi(tokenized_docs)
        logger.info("BM25 index updated")
    
    def get_relevant_documents(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Retrieve relevant documents using BM25.
        
        Args:
            query: Query text
            k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of relevant Document objects
        """
        if not self.bm25 or not self.documents:
            return []
        
        # Tokenize query
        tokenized_query = self._tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(tokenized_query)
        
        # Get top k indices
        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:k]
        
        # Retrieve documents
        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            
            # Apply metadata filter if provided
            if filter_metadata:
                if all(doc.metadata.get(k) == v for k, v in filter_metadata.items()):
                    results.append((doc, float(scores[idx])))
            else:
                results.append((doc, float(scores[idx])))
        
        # Sort by score and return
        results.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, _ in results]

