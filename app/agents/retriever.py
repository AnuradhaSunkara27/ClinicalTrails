"""Retriever Agent: Executes retrieval plan across Graph and Vector stores."""

from typing import Dict, Any
from app.retrieval.hybrid_retriever import hybrid_retriever
from app.monitoring.logging_config import logger


class RetrieverAgent:
    """Executes multi-channel retrieval."""

    def retrieve(self, plan: Dict[str, Any]) -> Dict[str, Any]:
        """Execute hybrid retrieval according to planner specifications."""
        query = plan["query"]
        filter_nct = plan["entities"]["nct_ids"][0] if plan["entities"]["nct_ids"] else None

        retrieval_data = hybrid_retriever.retrieve(
            query=query,
            filter_nct_id=filter_nct
        )

        logger.info(
            f"Retriever Agent fetched: {len(retrieval_data['graph_results'])} graph records, "
            f"{len(retrieval_data['vector_results'])} vector chunks."
        )

        return {
            "query": query,
            "plan": plan,
            "entities": retrieval_data["entities"],
            "graph_results": retrieval_data["graph_results"],
            "vector_results": retrieval_data["vector_results"],
            "contradictions": retrieval_data["contradictions"],
            "evidence_coverage": retrieval_data["evidence_coverage"],
            "has_evidence": retrieval_data["has_evidence"]
        }


retriever_agent = RetrieverAgent()
