"""FastAPI application for the RAG orchestrator."""
import logging
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Any, Optional
import asyncio

from src.orchestrator import RAGOrchestrator
from src.config import settings

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Agentic Multi-Source RAG Orchestrator",
    description="Production-grade RAG system with multi-source retrieval, hybrid search, and intelligent routing",
    version="1.0.0"
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize orchestrator
orchestrator = RAGOrchestrator()


# Request/Response models
class QueryRequest(BaseModel):
    query: str
    k: int = 5
    rerank: bool = True


class IngestPDFRequest(BaseModel):
    pdf_path: str
    metadata: Optional[Dict[str, Any]] = None


class IngestWebRequest(BaseModel):
    url: str
    metadata: Optional[Dict[str, Any]] = None


class IngestSQLRequest(BaseModel):
    table_name: str
    limit: int = 1000


@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "message": "Agentic Multi-Source RAG Orchestrator API",
        "version": "1.0.0",
        "endpoints": {
            "query": "/query",
            "ingest_pdf": "/ingest/pdf",
            "ingest_web": "/ingest/web",
            "ingest_sql": "/ingest/sql",
            "health": "/health"
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    return {"status": "healthy"}


@app.post("/ingest/pdf")
async def ingest_pdf(request: IngestPDFRequest):
    """Ingest a PDF document."""
    try:
        orchestrator.ingest_pdf(request.pdf_path, request.metadata)
        return {"status": "success", "message": f"Ingested PDF: {request.pdf_path}"}
    except Exception as e:
        logger.error(f"Error ingesting PDF: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/web")
async def ingest_web(request: IngestWebRequest):
    """Ingest a web page."""
    try:
        orchestrator.ingest_web(request.url, request.metadata)
        return {"status": "success", "message": f"Ingested web page: {request.url}"}
    except Exception as e:
        logger.error(f"Error ingesting web page: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest/sql")
async def ingest_sql(request: IngestSQLRequest):
    """Ingest a SQL table."""
    try:
        orchestrator.ingest_sql_table(request.table_name, request.limit)
        return {"status": "success", "message": f"Ingested SQL table: {request.table_name}"}
    except Exception as e:
        logger.error(f"Error ingesting SQL table: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query")
async def query(request: QueryRequest):
    """Query the RAG system with streaming response."""
    try:
        result = await orchestrator.query(
            query=request.query,
            k=request.k,
            rerank=request.rerank,
            stream=True
        )
        
        async def generate():
            """Generate streaming response."""
            yield f"data: {result['routing_decision']}\n\n"
            async for chunk in result["stream"]:
                yield f"data: {chunk}\n\n"
            yield f"data: [CITATIONS]{result['citations']}\n\n"
        
        return StreamingResponse(
            generate(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
            }
        )
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query/sync")
async def query_sync(request: QueryRequest):
    """Query the RAG system with synchronous response."""
    try:
        result = await orchestrator.query(
            query=request.query,
            k=request.k,
            rerank=request.rerank,
            stream=False
        )
        return result
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=True
    )

