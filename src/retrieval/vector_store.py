"""Vector store implementation using FAISS."""
import logging
import pickle
from pathlib import Path
from typing import List, Dict, Any, Optional
import numpy as np
import faiss
from langchain.schema import Document
from langchain_openai import OpenAIEmbeddings
from sentence_transformers import SentenceTransformer

logger = logging.getLogger(__name__)


class VectorStore:
    """FAISS-based vector store for semantic search."""
    
    def __init__(
        self,
        embedding_model: str = "text-embedding-ada-002",
        use_openai: bool = True,
        dimension: int = 1536,
        index_path: Optional[str] = None
    ):
        """
        Initialize vector store.
        
        Args:
            embedding_model: Name of embedding model
            use_openai: Whether to use OpenAI embeddings
            dimension: Embedding dimension
            index_path: Path to save/load FAISS index
        """
        self.embedding_model = embedding_model
        self.use_openai = use_openai
        self.dimension = dimension
        self.index_path = index_path
        
        # Initialize embedding model
        if use_openai:
            from src.config import settings
            self.embeddings = OpenAIEmbeddings(
                model=embedding_model,
                openai_api_key=settings.openai_api_key
            )
            self.dimension = 1536  # OpenAI ada-002 dimension
        else:
            self.embeddings = SentenceTransformer(embedding_model)
            self.dimension = self.embeddings.get_sentence_embedding_dimension()
        
        # Initialize FAISS index
        self.index: Optional[faiss.Index] = None
        self.documents: List[Document] = []
        self.metadata_store: List[Dict[str, Any]] = []
        
        # Load existing index if path provided
        if index_path and Path(index_path).exists():
            self.load(index_path)
        else:
            self.index = faiss.IndexFlatL2(self.dimension)
    
    def add_documents(self, documents: List[Document]) -> None:
        """
        Add documents to the vector store.
        
        Args:
            documents: List of Document objects to add
        """
        if not documents:
            return
        
        logger.info(f"Adding {len(documents)} documents to vector store")
        
        # Generate embeddings
        texts = [doc.page_content for doc in documents]
        
        if self.use_openai:
            embeddings_list = self.embeddings.embed_documents(texts)
        else:
            embeddings_list = self.embeddings.encode(texts, show_progress_bar=False)
            embeddings_list = [emb.tolist() for emb in embeddings_list]
        
        # Convert to numpy array
        embeddings_array = np.array(embeddings_list).astype("float32")
        
        # Add to FAISS index
        if self.index.ntotal == 0:
            self.index = faiss.IndexFlatL2(self.dimension)
        
        self.index.add(embeddings_array)
        
        # Store documents and metadata
        self.documents.extend(documents)
        self.metadata_store.extend([doc.metadata for doc in documents])
        
        logger.info(f"Vector store now contains {self.index.ntotal} vectors")
    
    def similarity_search(
        self,
        query: str,
        k: int = 5,
        filter_metadata: Optional[Dict[str, Any]] = None
    ) -> List[Document]:
        """
        Perform similarity search.
        
        Args:
            query: Query text
            k: Number of results to return
            filter_metadata: Optional metadata filters
            
        Returns:
            List of relevant Document objects
        """
        if self.index.ntotal == 0:
            return []
        
        # Generate query embedding
        if self.use_openai:
            query_embedding = self.embeddings.embed_query(query)
        else:
            query_embedding = self.embeddings.encode([query])[0].tolist()
        
        query_vector = np.array([query_embedding]).astype("float32")
        
        # Search
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_vector, k)
        
        # Retrieve documents
        results = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx < len(self.documents):
                doc = self.documents[idx]
                
                # Apply metadata filter if provided
                if filter_metadata:
                    if all(doc.metadata.get(k) == v for k, v in filter_metadata.items()):
                        results.append((doc, float(distance)))
                else:
                    results.append((doc, float(distance)))
        
        # Sort by distance and return documents
        results.sort(key=lambda x: x[1])
        return [doc for doc, _ in results]
    
    def save(self, path: str) -> None:
        """Save the index and documents to disk."""
        logger.info(f"Saving vector store to {path}")
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, f"{path}.index")
        
        # Save documents and metadata
        with open(f"{path}.docs", "wb") as f:
            pickle.dump({"documents": self.documents, "metadata": self.metadata_store}, f)
    
    def load(self, path: str) -> None:
        """Load the index and documents from disk."""
        logger.info(f"Loading vector store from {path}")
        
        # Load FAISS index
        self.index = faiss.read_index(f"{path}.index")
        
        # Load documents and metadata
        with open(f"{path}.docs", "rb") as f:
            data = pickle.load(f)
            self.documents = data["documents"]
            self.metadata_store = data["metadata"]
        
        logger.info(f"Loaded {len(self.documents)} documents from vector store")

