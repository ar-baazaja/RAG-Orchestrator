"""SQL database ingestion for structured data."""
import logging
from typing import List, Dict, Any, Optional
from sqlalchemy import create_engine, text, inspect
from sqlalchemy.engine import Engine
from langchain.schema import Document

logger = logging.getLogger(__name__)


class SQLIngester:
    """Ingests data from SQL databases and converts to documents."""
    
    def __init__(self, database_url: str):
        """
        Initialize SQL ingester.
        
        Args:
            database_url: SQLAlchemy database URL
        """
        self.database_url = database_url
        self.engine: Optional[Engine] = None
    
    def connect(self) -> None:
        """Establish database connection."""
        try:
            self.engine = create_engine(self.database_url)
            logger.info("Connected to database")
        except Exception as e:
            logger.error(f"Error connecting to database: {e}")
            raise
    
    def get_table_schema(self, table_name: str) -> Dict[str, Any]:
        """
        Get schema information for a table.
        
        Args:
            table_name: Name of the table
            
        Returns:
            Dictionary with schema information
        """
        if not self.engine:
            self.connect()
        
        inspector = inspect(self.engine)
        columns = inspector.get_columns(table_name)
        
        return {
            "table_name": table_name,
            "columns": [
                {
                    "name": col["name"],
                    "type": str(col["type"]),
                    "nullable": col.get("nullable", True)
                }
                for col in columns
            ]
        }
    
    def ingest_table(
        self,
        table_name: str,
        limit: int = 1000,
        metadata: Dict[str, Any] = None
    ) -> List[Document]:
        """
        Ingest data from a SQL table.
        
        Args:
            table_name: Name of the table to ingest
            limit: Maximum number of rows to ingest
            metadata: Additional metadata
            
        Returns:
            List of Document objects
        """
        try:
            if not self.engine:
                self.connect()
            
            logger.info(f"Ingesting table: {table_name}")
            
            # Get schema
            schema = self.get_table_schema(table_name)
            
            # Query data
            query = text(f"SELECT * FROM {table_name} LIMIT :limit")
            result = self.engine.execute(query, {"limit": limit})
            rows = result.fetchall()
            
            # Get column names
            columns = [col["name"] for col in schema["columns"]]
            
            # Convert rows to documents
            documents = []
            for idx, row in enumerate(rows):
                # Create a text representation of the row
                row_dict = dict(zip(columns, row))
                text_content = f"Table: {table_name}\n"
                text_content += "\n".join([f"{k}: {v}" for k, v in row_dict.items()])
                
                # Create document
                doc_metadata = {
                    "source": f"{table_name}:row_{idx}",
                    "source_type": "sql",
                    "table_name": table_name,
                    "row_index": idx,
                    "schema": schema,
                    **(metadata or {})
                }
                
                documents.append(
                    Document(
                        page_content=text_content,
                        metadata=doc_metadata
                    )
                )
            
            logger.info(f"Created {len(documents)} documents from table")
            return documents
            
        except Exception as e:
            logger.error(f"Error ingesting table {table_name}: {e}")
            raise

