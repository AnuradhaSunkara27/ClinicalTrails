"""Neo4j Client with connection pooling and local graph database fallback."""

import json
from typing import Dict, Any, List, Optional
from app.config import settings
from app.monitoring.logging_config import logger


class Neo4jClient:
    """Manages connection to Neo4j database or delegates to local graph engine."""

    def __init__(self):
        self.driver = None
        self.is_connected = False
        self._init_connection()

    def _init_connection(self):
        try:
            from neo4j import GraphDatabase
            self.driver = GraphDatabase.driver(
                settings.NEO4J_URI,
                auth=(settings.NEO4J_USERNAME, settings.NEO4J_PASSWORD)
            )
            # Verify connectivity
            self.driver.verify_connectivity()
            self.is_connected = True
            logger.info(f"Connected to Neo4j instance at {settings.NEO4J_URI}")
        except Exception as e:
            logger.warning(
                f"Neo4j connection could not be established ({e}). "
                f"Operating in local graph database engine mode."
            )
            self.is_connected = False
            self.driver = None

    def execute_query(self, query: str, parameters: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """Execute a Cypher query on Neo4j if available."""
        if not self.is_connected or not self.driver:
            return []

        parameters = parameters or {}
        try:
            with self.driver.session() as session:
                result = session.run(query, parameters)
                return [record.data() for record in result]
        except Exception as e:
            logger.error(f"Error executing Cypher query: {e}")
            return []

    def close(self):
        if self.driver:
            self.driver.close()


neo4j_client = Neo4jClient()
