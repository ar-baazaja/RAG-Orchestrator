"""Web page ingestion with content extraction."""
import logging
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


class WebIngester:
    """Ingests web pages and extracts meaningful content."""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200
    ):
        """
        Initialize web ingester.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    
    def ingest(self, url: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """
        Ingest a web page and return document chunks.
        
        Args:
            url: URL to fetch
            metadata: Additional metadata to attach
            
        Returns:
            List of Document objects with chunks
        """
        try:
            logger.info(f"Ingesting web page: {url}")
            
            # Fetch webpage
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # Parse HTML
            soup = BeautifulSoup(response.content, "html.parser")
            
            # Remove script and style elements
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Extract text
            text = soup.get_text(separator="\n", strip=True)
            
            # Clean up whitespace
            lines = [line.strip() for line in text.split("\n") if line.strip()]
            clean_text = "\n".join(lines)
            
            # Create base metadata
            parsed_url = urlparse(url)
            base_metadata = {
                "source": url,
                "source_type": "web",
                "domain": parsed_url.netloc,
                "path": parsed_url.path,
                **(metadata or {})
            }
            
            # Split into chunks
            chunks = self.text_splitter.create_documents(
                texts=[clean_text],
                metadatas=[base_metadata]
            )
            
            # Add chunk-specific metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = idx
                chunk.metadata["chunk_index"] = idx
            
            logger.info(f"Created {len(chunks)} chunks from web page")
            return chunks
            
        except Exception as e:
            logger.error(f"Error ingesting web page {url}: {e}")
            raise

