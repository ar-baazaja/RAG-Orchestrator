"""Example script to demonstrate the RAG orchestrator."""
import asyncio
import logging
from src.orchestrator import RAGOrchestrator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


async def main():
    """Run example queries."""
    orchestrator = RAGOrchestrator()
    
    # Example: Ingest some documents (uncomment when you have files)
    # orchestrator.ingest_pdf("data/sample.pdf")
    # orchestrator.ingest_web("https://example.com/article")
    
    # Example queries
    queries = [
        "What are the main topics discussed?",
        "Summarize the key findings",
        "What information is available about the data?"
    ]
    
    for query in queries:
        logger.info(f"\n{'='*60}")
        logger.info(f"Query: {query}")
        logger.info(f"{'='*60}")
        
        result = await orchestrator.query(query, k=3, stream=False)
        
        logger.info(f"\nRouting Decision: {result['routing_decision']}")
        logger.info(f"\nResponse:\n{result['response']}")
        logger.info(f"\nCitations: {len(result['citations'])} sources")
        
        for citation in result['citations']:
            logger.info(f"  - {citation['source']} ({citation['source_type']})")


if __name__ == "__main__":
    asyncio.run(main())

