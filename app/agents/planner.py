"""Planner Agent: Interprets queries, detects intents, and designs retrieval strategy."""

from typing import Dict, Any
from app.retrieval.hybrid_retriever import hybrid_retriever
from app.monitoring.logging_config import logger


class PlannerAgent:
    """Analyzes questions and creates an execution plan for the retriever."""

    def plan(self, query: str) -> Dict[str, Any]:
        """Generate a structured retrieval plan based on query characteristics."""
        entities = hybrid_retriever.extract_entities(query)
        q_lower = query.lower()

        # Strategy selection
        needs_graph = False
        needs_vector = True
        plan_type = "general_semantic"

        # Multi-hop trial relationship query
        if entities["drugs"] and entities["conditions"]:
            needs_graph = True
            plan_type = "graph_multi_hop_drug_condition"
        elif entities["nct_ids"]:
            needs_graph = True
            plan_type = "specific_trial_lookup"
        elif entities["drugs"]:
            needs_graph = True
            plan_type = "graph_drug_lookup"
        elif entities["conditions"]:
            needs_graph = True
            plan_type = "graph_condition_lookup"
        elif any(k in q_lower for k in ["phase", "sponsor", "relationship", "connected", "compare"]):
            needs_graph = True
            plan_type = "graph_relational_search"

        plan = {
            "query": query,
            "entities": entities,
            "needs_graph": needs_graph,
            "needs_vector": needs_vector,
            "plan_type": plan_type,
            "description": f"Strategy '{plan_type}' prioritizing {'Graph + Vector' if needs_graph else 'Vector Search'}."
        }

        logger.info(f"Planner Agent generated plan: {plan['plan_type']} for '{query}'")
        return plan


planner_agent = PlannerAgent()
