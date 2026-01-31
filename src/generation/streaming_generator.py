"""Streaming response generator for RAG."""
import logging
from typing import AsyncIterator, List, Dict, Any
from langchain_openai import ChatOpenAI
from langchain.schema import Document
from langchain.prompts import ChatPromptTemplate
from src.config import settings

logger = logging.getLogger(__name__)


class StreamingGenerator:
    """Generates streaming responses with source citations."""
    
    def __init__(self):
        """Initialize streaming generator."""
        self.llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0.7,
            streaming=True,
            openai_api_key=settings.openai_api_key
        )
        
        self.prompt_template = ChatPromptTemplate.from_messages([
            ("system", """You are a helpful AI assistant that answers questions based on the provided context.
            
Guidelines:
- Use only information from the provided context
- Cite sources using [Source: <source_name>] format
- If the context doesn't contain enough information, say so
- Be concise and accurate
- Format your response clearly"""),
            ("human", """Context:
{context}

Question: {query}

Answer:""")
        ])
    
    def format_context(self, documents: List[Document]) -> str:
        """
        Format documents into context string.
        
        Args:
            documents: List of retrieved documents
            
        Returns:
            Formatted context string
        """
        context_parts = []
        for idx, doc in enumerate(documents, 1):
            source = doc.metadata.get("source", "Unknown")
            source_type = doc.metadata.get("source_type", "unknown")
            context_parts.append(
                f"[Document {idx} - Source: {source} ({source_type})]\n{doc.page_content}\n"
            )
        return "\n".join(context_parts)
    
    async def generate_stream(
        self,
        query: str,
        documents: List[Document]
    ) -> AsyncIterator[str]:
        """
        Generate streaming response.
        
        Args:
            query: User query
            documents: Retrieved documents
            
        Yields:
            Chunks of the response
        """
        try:
            context = self.format_context(documents)
            
            messages = self.prompt_template.format_messages(
                context=context,
                query=query
            )
            
            async for chunk in self.llm.astream(messages):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            logger.error(f"Error generating stream: {e}")
            yield f"Error: {str(e)}"
    
    def get_citations(self, documents: List[Document]) -> List[Dict[str, Any]]:
        """
        Extract citation information from documents.
        
        Args:
            documents: Retrieved documents
            
        Returns:
            List of citation dictionaries
        """
        citations = []
        seen_sources = set()
        
        for doc in documents:
            source = doc.metadata.get("source", "Unknown")
            if source not in seen_sources:
                citations.append({
                    "source": source,
                    "source_type": doc.metadata.get("source_type", "unknown"),
                    "metadata": {k: v for k, v in doc.metadata.items() 
                               if k not in ["source", "source_type"]}
                })
                seen_sources.add(source)
        
        return citations

