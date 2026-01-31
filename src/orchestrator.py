"""Main orchestrator for the multi-source RAG system."""
import logging
from typing import List, Dict, Any, Optional
from langchain.schema import Document

from src.ingestion.pdf_ingester import PDFIngester
from src.ingestion.web_ingester import WebIngester
from src.ingestion.sql_ingester import SQLIngester
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.routing.query_router import QueryRouter
from src.reranking.cross_encoder import CrossEncoderReranker
from src.generation.streaming_generator import StreamingGenerator
from src.config import settings

logger = logging.getLogger(__name__)


class RAGOrchestrator:
    """Orchestrates the entire RAG pipeline."""
    
    def __init__(self):
        """Initialize the orchestrator."""
        # Initialize components
        self.vector_store = VectorStore(
            embedding_model=settings.embedding_model,
            use_openai=True,
            index_path=settings.faiss_index_path
        )
        
        self.bm25_retriever = BM25Retriever()
        self.hybrid_retriever = HybridRetriever(
            vector_store=self.vector_store,
            bm25_retriever=self.bm25_retriever
        )
        
        self.query_router = QueryRouter()
        self.reranker = CrossEncoderReranker()
        self.generator = StreamingGenerator()
        
        # Ingestion components
        self.pdf_ingester = PDFIngester()
        self.web_ingester = WebIngester()
        self.sql_ingester = None
        if settings.database_url:
            self.sql_ingester = SQLIngester(settings.database_url)
            self.sql_ingester.connect()
        
        # Source-specific retrievers
        self.source_retrievers: Dict[str, HybridRetriever] = {}
    
    def ingest_pdf(self, pdf_path: str, metadata: Dict[str, Any] = None) -> None:
        """Ingest a PDF document."""
        documents = self.pdf_ingester.ingest(pdf_path, metadata)
        self.vector_store.add_documents(documents)
        self.bm25_retriever.add_documents(documents)
        logger.info(f"Ingested PDF: {pdf_path}")
    
    def ingest_web(self, url: str, metadata: Dict[str, Any] = None) -> None:
        """Ingest a web page."""
        documents = self.web_ingester.ingest(url, metadata)
        self.vector_store.add_documents(documents)
        self.bm25_retriever.add_documents(documents)
        logger.info(f"Ingested web page: {url}")
    
    def ingest_sql_table(self, table_name: str, limit: int = 1000) -> None:
        """Ingest a SQL table."""
        if not self.sql_ingester:
            raise ValueError("SQL ingester not initialized. Set DATABASE_URL in config.")
        
        documents = self.sql_ingester.ingest_table(table_name, limit)
        self.vector_store.add_documents(documents)
        self.bm25_retriever.add_documents(documents)
        logger.info(f"Ingested SQL table: {table_name}")
    
    async def query(
        self,
        query: str,
        k: int = 5,
        rerank: bool = True,
        stream: bool = True
    ) -> Dict[str, Any]:
        """
        Process a query through the RAG pipeline.
        
        Args:
            query: User query
            k: Number of documents to retrieve
            rerank: Whether to apply re-ranking
            stream: Whether to stream the response
            
        Returns:
            Dictionary with response and metadata
        """
        logger.info(f"Processing query: {query}")
        
        # Step 1: Route query to sources
        routing_decision = self.query_router.route(query)
        
        # Step 2: Retrieve from hybrid retriever
        # Filter by source type if routing decision specifies
        filter_metadata = None
        if len(routing_decision.sources) < 3:  # Not all sources
            # For simplicity, we'll retrieve from all and filter later
            # In production, you'd have separate indexes per source
            pass
        
        retrieved_docs = self.hybrid_retriever.retrieve(query, k=k*2)
        
        # Step 3: Re-rank if enabled
        if rerank:
            retrieved_docs = self.reranker.rerank(query, retrieved_docs, top_k=k)
        else:
            retrieved_docs = retrieved_docs[:k]
        
        # Step 4: Generate response
        citations = self.generator.get_citations(retrieved_docs)
        
        if stream:
            return {
                "query": query,
                "routing_decision": routing_decision.dict(),
                "citations": citations,
                "stream": self.generator.generate_stream(query, retrieved_docs)
            }
        else:
            # Non-streaming (for evaluation)
            response_text = ""
            async for chunk in self.generator.generate_stream(query, retrieved_docs):
                response_text += chunk
            
            return {
                "query": query,
                "response": response_text,
                "routing_decision": routing_decision.dict(),
                "citations": citations,
                "retrieved_docs": len(retrieved_docs)
            }
    
    def save_index(self, path: str = None) -> None:
        """Save the vector index."""
        save_path = path or settings.faiss_index_path
        self.vector_store.save(save_path)
        logger.info(f"Index saved to {save_path}")

