"""Setup script for agentic-rag-orchestrator."""
from setuptools import setup, find_packages

setup(
    name="agentic-rag-orchestrator",
    version="1.0.0",
    description="Production-grade multi-source RAG system with intelligent routing",
    author="Your Name",
    packages=find_packages(),
    install_requires=[
        "fastapi>=0.104.1",
        "uvicorn[standard]>=0.24.0",
        "langchain>=0.1.0",
        "langchain-openai>=0.0.2",
        "openai>=1.3.7",
        "sentence-transformers>=2.2.2",
        "faiss-cpu>=1.7.4",
        "rank-bm25>=0.2.2",
        "pypdf>=3.17.1",
        "beautifulsoup4>=4.12.2",
        "requests>=2.31.0",
        "pydantic>=2.5.2",
        "pydantic-settings>=2.1.0",
        "python-dotenv>=1.0.0",
        "numpy>=1.24.3",
        "ragas>=0.1.7",
    ],
    python_requires=">=3.9",
)

