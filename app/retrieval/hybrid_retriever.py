"""Hybrid Retriever combining Vector Search and Knowledge Graph traversals."""

import re
from typing import Dict, Any, List, Optional
from app.config import settings
from app.vectorstore.pinecone_store import vector_store
from app.knowledge_graph.graph_builder import graph_builder
from app.monitoring.logging_config import logger


class HybridRetriever:
    """Orchestrates multi-modal retrieval across Neo4j graph and Pinecone vectors."""

    def __init__(self):
        self.vector_store = vector_store
        self.graph_builder = graph_builder

    def extract_entities(self, query: str) -> Dict[str, Any]:
        """Extract NCT IDs, drugs, conditions, and phases mentioned in the query."""
        entities: Dict[str, Any] = {
            "nct_ids": [],
            "drugs": [],
            "conditions": [],
            "phases": []
        }

        # 1. NCT IDs regex
        nct_matches = re.findall(r"\bNCT\d{8}\b", query, re.IGNORECASE)
        entities["nct_ids"] = [m.upper() for m in set(nct_matches)]

        # 2. Extract Phase mentions
        phase_matches = re.findall(r"\b(Phase\s*[1-4]|Phase\s*I{1,3}|Early\s*Phase\s*1)\b", query, re.IGNORECASE)
        entities["phases"] = list(set(phase_matches))

        # 3. Match against known graph drugs
        query_lower = query.lower()
        known_drugs = self.graph_builder.nodes.get("Drug", {})
        for drug_name in known_drugs.keys():
            if len(drug_name) >= 3 and re.search(rf"\b{re.escape(drug_name.lower())}\b", query_lower):
                entities["drugs"].append(drug_name)

        # 4. Match against known graph conditions
        known_conditions = self.graph_builder.nodes.get("Condition", {})
        for cond_name in known_conditions.keys():
            if len(cond_name) >= 3 and re.search(rf"\b{re.escape(cond_name.lower())}\b", query_lower):
                entities["conditions"].append(cond_name)

        return entities

    def retrieve(
        self,
        query: str,
        top_k: int = settings.MAX_RETRIEVAL_RESULTS,
        filter_nct_id: Optional[str] = None
    ) -> Dict[str, Any]:
        """Execute hybrid retrieval combining graph multi-hop lookups and vector chunk search."""
        entities = self.extract_entities(query)
        if filter_nct_id and filter_nct_id not in entities["nct_ids"]:
            entities["nct_ids"].append(filter_nct_id)

        graph_results: List[Dict[str, Any]] = []
        vector_results: List[Dict[str, Any]] = []

        # 1. Knowledge Graph Retrieval
        # Case A: Both drug and condition identified -> multi-hop query
        if entities["drugs"] and entities["conditions"]:
            for d in entities["drugs"]:
                for c in entities["conditions"]:
                    res = self.graph_builder.find_trials_by_drug_and_condition(d, c)
                    graph_results.extend(res)

        # Case B: Only drug identified
        elif entities["drugs"]:
            for d in entities["drugs"]:
                res = self.graph_builder.find_trials_by_drug(d)
                graph_results.extend(res)

        # Case C: Only condition identified
        elif entities["conditions"]:
            for c in entities["conditions"]:
                res = self.graph_builder.find_trials_by_condition(c)
                graph_results.extend(res)

        # Case D: Specific NCT ID specified -> connected trials
        for nct in entities["nct_ids"]:
            connected = self.graph_builder.find_connected_trials(nct)
            graph_results.extend(connected)

        # Deduplicate graph results by nct_id
        dedup_graph: Dict[str, Dict[str, Any]] = {}
        for item in graph_results:
            nct = item.get("nct_id") or item.get("connected_nct_id")
            if nct and nct not in dedup_graph:
                dedup_graph[nct] = item
        final_graph_results = list(dedup_graph.values())[:top_k]

        # 2. Vector Store Similarity Search
        vector_results = self.vector_store.similarity_search(
            query=query,
            top_k=top_k,
            filter_nct_id=filter_nct_id or (entities["nct_ids"][0] if entities["nct_ids"] else None)
        )

        # 3. Detect contradictions
        contradictions = self._detect_contradictions(final_graph_results, vector_results)

        # 4. Calculate evidence coverage score
        coverage_score = self._compute_coverage(final_graph_results, vector_results, entities)

        return {
            "query": query,
            "entities": entities,
            "graph_results": final_graph_results,
            "vector_results": vector_results,
            "contradictions": contradictions,
            "evidence_coverage": coverage_score,
            "has_evidence": bool(final_graph_results or vector_results)
        }

    def _detect_contradictions(
        self,
        graph_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]]
    ) -> List[str]:
        """Detect conflicting statuses or phase assignments among retrieved records."""
        contradictions = []
        status_map: Dict[str, str] = {}
        phase_map: Dict[str, str] = {}

        for item in graph_results:
            nct = item.get("nct_id")
            if nct:
                if "status" in item:
                    status_map[nct] = item["status"]
                if "phase" in item:
                    phase_map[nct] = item["phase"]

        for chunk in vector_results:
            nct = chunk.get("nct_id")
            content = chunk.get("content", "")
            # Check for conflicting completion statuses
            if nct in status_map:
                current_status = status_map[nct].upper()
                if "TERMINATED" in content.upper() and current_status == "COMPLETED":
                    contradictions.append(
                        f"Status ambiguity for {nct}: Graph reports '{current_status}' "
                        f"while document text mentions 'TERMINATED'."
                    )
                elif "WITHDRAWN" in content.upper() and current_status == "RECRUITING":
                    contradictions.append(
                        f"Status ambiguity for {nct}: Graph reports '{current_status}' "
                        f"while document text mentions 'WITHDRAWN'."
                    )

        return list(set(contradictions))

    def _compute_coverage(
        self,
        graph_results: List[Dict[str, Any]],
        vector_results: List[Dict[str, Any]],
        entities: Dict[str, Any]
    ) -> float:
        """Compute an evidence coverage score between 0.0 and 1.0."""
        score = 0.0
        if graph_results:
            score += min(len(graph_results) * 0.2, 0.5)
        if vector_results:
            score += min(len(vector_results) * 0.15, 0.4)
        if entities["nct_ids"] or (entities["drugs"] and entities["conditions"]):
            score += 0.1
        return round(min(score, 1.0), 2)


hybrid_retriever = HybridRetriever()
