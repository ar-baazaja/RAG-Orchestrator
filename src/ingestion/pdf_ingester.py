"""PDF document ingestion with intelligent chunking."""
import logging
from typing import List, Dict, Any
from pathlib import Path
from pypdf import PdfReader
from langchain.text_splitters import RecursiveCharacterTextSplitter
from langchain.schema import Document

logger = logging.getLogger(__name__)


class PDFIngester:
    """Ingests PDF documents and splits them into chunks."""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separators: List[str] = None
    ):
        """
        Initialize PDF ingester.
        
        Args:
            chunk_size: Maximum size of each chunk
            chunk_overlap: Overlap between chunks
            separators: Text separators for splitting
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]
        
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=separators or ["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
    
    def ingest(self, pdf_path: str, metadata: Dict[str, Any] = None) -> List[Document]:
        """
        Ingest a PDF file and return document chunks.
        
        Args:
            pdf_path: Path to PDF file
            metadata: Additional metadata to attach to chunks
            
        Returns:
            List of Document objects with chunks
        """
        try:
            logger.info(f"Ingesting PDF: {pdf_path}")
            reader = PdfReader(pdf_path)
            
            # Extract text from all pages
            full_text = ""
            for page_num, page in enumerate(reader.pages, start=1):
                page_text = page.extract_text()
                full_text += f"\n\n--- Page {page_num} ---\n\n{page_text}"
            
            # Create base document
            base_metadata = {
                "source": str(pdf_path),
                "source_type": "pdf",
                "total_pages": len(reader.pages),
                **(metadata or {})
            }
            
            # Split into chunks
            chunks = self.text_splitter.create_documents(
                texts=[full_text],
                metadatas=[base_metadata]
            )
            
            # Add chunk-specific metadata
            for idx, chunk in enumerate(chunks):
                chunk.metadata["chunk_id"] = idx
                chunk.metadata["chunk_index"] = idx
            
            logger.info(f"Created {len(chunks)} chunks from PDF")
            return chunks
            
        except Exception as e:
            logger.error(f"Error ingesting PDF {pdf_path}: {e}")
            raise

