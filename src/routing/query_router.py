"""Intelligent query routing to determine optimal data sources."""
import logging
from typing import List, Dict, Any, Optional
from langchain_openai import ChatOpenAI
from langchain.prompts import ChatPromptTemplate
from langchain.schema import BaseOutputParser
from pydantic import BaseModel, Field
from src.config import settings

logger = logging.getLogger(__name__)


class SourceDecision(BaseModel):
    """Decision about which sources to query."""
    sources: List[str] = Field(description="List of source types to query: pdf, web, sql")
    reasoning: str = Field(description="Reasoning for source selection")
    confidence: float = Field(description="Confidence score 0-1")


class QueryRouter:
    """Routes queries to appropriate data sources using LLM."""
    
    def __init__(self):
        """Initialize query router."""
        self.llm = ChatOpenAI(
            model=settings.llm_model,
            temperature=0,
            openai_api_key=settings.openai_api_key
        )
        
        self.routing_prompt = ChatPromptTemplate.from_messages([
            ("system", """You are an intelligent query router for a multi-source RAG system.
            
Available sources:
- pdf: PDF documents (good for structured documents, reports, papers)
- web: Web pages (good for current information, articles, blogs)
- sql: SQL database (good for structured data, tables, records)

Analyze the query and determine which sources are most likely to contain relevant information.
Return a JSON object with:
- sources: list of source types to query (can be multiple)
- reasoning: brief explanation
- confidence: confidence score 0-1

Example queries:
- "What are the key findings in the research paper?" -> ["pdf"]
- "Latest news about AI" -> ["web"]
- "Show me customer orders from last month" -> ["sql"]
- "What does the documentation say about API authentication?" -> ["pdf", "web"]
"""),
            ("human", "Query: {query}")
        ])
    
    def route(self, query: str) -> SourceDecision:
        """
        Route a query to appropriate sources.
        
        Args:
            query: User query
            
        Returns:
            SourceDecision with selected sources
        """
        try:
            logger.info(f"Routing query: {query}")
            
            # Get LLM decision
            response = self.llm.invoke(
                self.routing_prompt.format_messages(query=query)
            )
            
            # Parse response (simple extraction, could use structured output)
            content = response.content
            
            # Extract JSON from response
            import json
            import re
            
            # Try to find JSON in response
            json_match = re.search(r'\{[^}]+\}', content, re.DOTALL)
            if json_match:
                decision_dict = json.loads(json_match.group())
            else:
                # Fallback: simple heuristic
                decision_dict = self._heuristic_route(query)
            
            # Validate and create decision
            sources = decision_dict.get("sources", [])
            if not isinstance(sources, list):
                sources = [sources] if sources else []
            
            # Ensure valid sources
            valid_sources = ["pdf", "web", "sql"]
            sources = [s for s in sources if s in valid_sources]
            
            # Default to all sources if none selected
            if not sources:
                sources = valid_sources
            
            decision = SourceDecision(
                sources=sources,
                reasoning=decision_dict.get("reasoning", "Default routing"),
                confidence=decision_dict.get("confidence", 0.7)
            )
            
            logger.info(f"Routed to sources: {decision.sources}")
            return decision
            
        except Exception as e:
            logger.error(f"Error routing query: {e}")
            # Fallback to heuristic routing
            return self._heuristic_route(query)
    
    def _heuristic_route(self, query: str) -> Dict[str, Any]:
        """Fallback heuristic routing."""
        query_lower = query.lower()
        
        sources = []
        if any(word in query_lower for word in ["pdf", "document", "paper", "report", "file"]):
            sources.append("pdf")
        if any(word in query_lower for word in ["web", "url", "website", "page", "article", "news"]):
            sources.append("web")
        if any(word in query_lower for word in ["database", "table", "sql", "record", "row", "query"]):
            sources.append("sql")
        
        if not sources:
            sources = ["pdf", "web", "sql"]  # Default to all
        
        return {
            "sources": sources,
            "reasoning": "Heuristic-based routing",
            "confidence": 0.6
        }

