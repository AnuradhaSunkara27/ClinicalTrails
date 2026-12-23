"""Validator Agent: Inspects retrieved evidence for grounding, sufficiency, and contradictions."""

from typing import Dict, Any, List
from app.monitoring.logging_config import logger


class ValidatorAgent:
    """Validates retrieval outputs prior to answer generation."""

    def validate(self, retrieval_output: Dict[str, Any]) -> Dict[str, Any]:
        """Validate evidence adequacy, detect contradictions, and assess grounding."""
        query = retrieval_output["query"]
        graph_results = retrieval_output.get("graph_results", [])
        vector_results = retrieval_output.get("vector_results", [])
        contradictions = retrieval_output.get("contradictions", [])
        coverage = retrieval_output.get("evidence_coverage", 0.0)

        is_sufficient = bool(graph_results or vector_results)
        missing_aspects: List[str] = []

        entities = retrieval_output.get("entities", {})
        if entities.get("drugs") and not any("drug" in g or "drugs" in g for g in graph_results):
            missing_aspects.append(f"No explicit graph links for drug(s): {', '.join(entities['drugs'])}")
        if entities.get("conditions") and not any("condition" in g or "conditions" in g for g in graph_results):
            missing_aspects.append(f"No explicit graph links for condition(s): {', '.join(entities['conditions'])}")

        status = "VALID"
        if not is_sufficient:
            status = "INSUFFICIENT_EVIDENCE"
        elif contradictions:
            status = "CONTRADICTIONS_DETECTED"

        logger.info(f"Validator Agent outcome: {status} (Coverage: {coverage}, Missing: {len(missing_aspects)})")

        return {
            "validation_status": status,
            "is_sufficient": is_sufficient,
            "evidence_coverage": coverage,
            "contradictions": contradictions,
            "missing_aspects": missing_aspects,
            "can_generate": is_sufficient
        }


validator_agent = ValidatorAgent()
