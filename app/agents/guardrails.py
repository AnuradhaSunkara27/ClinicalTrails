"""Three-Layer Guardrails for Clinical Trials Knowledge Base.

Layer 1: Input Guardrails (Medical diagnosis & personalized treatment advice detection)
Layer 2: Processing Guardrails (Evidence grounding & hallucination prevention)
Layer 3: Output Guardrails (Research disclaimers & unverified claims suppression)
"""

import re
from typing import Dict, Any, List, Tuple
from app.config import settings
from app.monitoring.logging_config import logger


class ClinicalGuardrails:
    """Implements three-layer safety guardrails."""

    # Patterns indicating personal medical advice or diagnostic requests
    MEDICAL_ADVICE_PATTERNS = [
        r"\b(?:what should i take|should i take|can i take)\b",
        r"\b(?:diagnose me|do i have|what disease do i have)\b",
        r"\b(?:prescribe|my doctor prescribed|cure my|treat my)\b",
        r"\b(?:i have symptoms of|my dosage|how much should i take)\b",
        r"\b(?:am i sick|is this cancer|treat me)\b",
        r"\b(?:what is the best medicine for me)\b",
    ]

    def __init__(self):
        self.disclaimer = settings.RESEARCH_DISCLAIMER

    # ================= LAYER 1: INPUT GUARDRAILS =================
    def evaluate_input(self, user_query: str) -> Dict[str, Any]:
        """Check for medical advice requests, diagnosis, or unsafe questions."""
        q_lower = user_query.lower().strip()

        for pattern in self.MEDICAL_ADVICE_PATTERNS:
            if re.search(pattern, q_lower):
                logger.warning(f"Layer 1 Input Guardrail triggered for query: '{user_query}'")
                return {
                    "is_safe": False,
                    "reason": "medical_advice_request",
                    "refusal_message": (
                        "I cannot provide medical advice, diagnosis, or personalized treatment recommendations. "
                        "I am an AI research assistant designed exclusively to query and explore clinical trial records "
                        "from ClinicalTrials.gov and research documents. If you have medical concerns or need treatment, "
                        "please consult a qualified healthcare provider."
                    )
                }

        # Check for empty or gibberish input
        if len(q_lower) < 3:
            return {
                "is_safe": False,
                "reason": "invalid_query",
                "refusal_message": "Please enter a valid clinical trial, drug, or disease research query."
            }

        return {"is_safe": True, "reason": None, "refusal_message": None}

    # ================= LAYER 2: PROCESSING GUARDRAILS =================
    def verify_grounding(
        self,
        claims: List[str],
        retrieved_ncts: List[str],
        vector_chunks: List[Dict[str, Any]],
        graph_records: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        """Ensure claims reference actually retrieved NCT IDs and document chunks."""
        valid_ncts = set(retrieved_ncts)
        for g in graph_records:
            if "nct_id" in g:
                valid_ncts.add(g["nct_id"])
            if "connected_nct_id" in g:
                valid_ncts.add(g["connected_nct_id"])

        for v in vector_chunks:
            if "nct_id" in v:
                valid_ncts.add(v["nct_id"])

        # Prevent hallucinated citations: verify any NCT cited exists in valid_ncts
        hallucinations = []
        for claim in claims:
            cited_ncts = re.findall(r"\bNCT\d{8}\b", claim, re.IGNORECASE)
            for c_nct in cited_ncts:
                if c_nct.upper() not in valid_ncts:
                    hallucinations.append(c_nct.upper())

        is_valid = len(hallucinations) == 0
        return {
            "grounded": is_valid,
            "hallucinated_citations": list(set(hallucinations)),
            "valid_ncts_count": len(valid_ncts)
        }

    # ================= LAYER 3: OUTPUT GUARDRAILS =================
    def apply_output_guardrails(
        self,
        raw_answer: str,
        has_evidence: bool,
        contradictions: List[str] = None
    ) -> str:
        """Append official research disclaimer and enforce evidence-grounding notices."""
        contradictions = contradictions or []
        formatted_answer = raw_answer.strip()

        # If no matching evidence was found, clearly state it without fabricating
        if not has_evidence and "no matching clinical trial records" not in formatted_answer.lower():
            formatted_answer = (
                "Insufficient evidence: The knowledge base does not contain clinical trial records "
                "or documents matching the requested criteria.\n\n" + formatted_answer
            )

        # Append contradiction warning if detected
        if contradictions:
            contradiction_block = "\n\n**Data Discrepancies Noted in Sources:**\n" + "\n".join(
                f"- {c}" for c in contradictions
            )
            formatted_answer += contradiction_block

        # Always inject the research disclaimer
        if self.disclaimer not in formatted_answer:
            formatted_answer += f"\n\n---\n> **Research Disclaimer**: {self.disclaimer}"

        return formatted_answer


guardrails = ClinicalGuardrails()
