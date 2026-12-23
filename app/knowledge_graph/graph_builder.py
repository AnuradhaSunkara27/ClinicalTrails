"""Knowledge Graph builder, traversals, and multi-hop queries."""

import json
from typing import Dict, Any, List, Optional
from app.config import settings
from app.knowledge_graph.neo4j_client import neo4j_client
from app.knowledge_graph import cypher_queries
from app.monitoring.logging_config import logger


class KnowledgeGraphBuilder:
    """Manages graph construction, synchronization, and multi-hop Cypher queries."""

    def __init__(self):
        self.local_file = settings.LOCAL_GRAPH_STORE_FILE
        self.nodes: Dict[str, Dict[str, Any]] = {
            "ClinicalTrial": {},
            "Drug": {},
            "Condition": {},
            "Sponsor": {},
            "Intervention": {},
            "Phase": {}
        }
        self.relationships: List[Dict[str, Any]] = []
        self._load_local_graph()

    def _load_local_graph(self):
        if self.local_file.exists():
            try:
                with open(self.local_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.nodes = data.get("nodes", self.nodes)
                    self.relationships = data.get("relationships", [])
                    logger.info(
                        f"Loaded local graph: {len(self.nodes['ClinicalTrial'])} trials, "
                        f"{len(self.nodes['Drug'])} drugs, {len(self.relationships)} relationships."
                    )
            except Exception as e:
                logger.warning(f"Error loading local graph store: {e}")

    def _save_local_graph(self):
        try:
            with open(self.local_file, "w", encoding="utf-8") as f:
                json.dump({
                    "nodes": self.nodes,
                    "relationships": self.relationships
                }, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving local graph: {e}")

    def build_from_records(self, records: List[Dict[str, Any]]) -> Dict[str, int]:
        """Ingest trial records into graph database and local store."""
        if neo4j_client.is_connected:
            for stmt in cypher_queries.CREATE_CONSTRAINTS:
                neo4j_client.execute_query(stmt)

        created_trials = 0
        for rec in records:
            nct_id = rec["nct_id"]
            title = rec.get("title", "")
            status = rec.get("status", "UNKNOWN")
            phase = rec.get("phase", "Not Applicable")
            start_date = rec.get("start_date", "")
            completion_date = rec.get("completion_date", "")
            source_url = rec.get("source_url", f"https://clinicaltrials.gov/study/{nct_id}")

            drugs = rec.get("drugs", [])
            conditions = rec.get("conditions", [])
            sponsors = rec.get("sponsors", [])
            interventions = rec.get("interventions", [])

            # 1. Neo4j execution if connected
            if neo4j_client.is_connected:
                params = {
                    "nct_id": nct_id,
                    "title": title,
                    "status": status,
                    "phase": phase,
                    "start_date": start_date,
                    "completion_date": completion_date,
                    "source_url": source_url,
                    "drugs": drugs,
                    "conditions": conditions,
                    "sponsors": sponsors,
                    "interventions": interventions
                }
                neo4j_client.execute_query(cypher_queries.UPSERT_TRIAL_GRAPH, params)

            # 2. Local graph store updates
            self.nodes["ClinicalTrial"][nct_id] = {
                "nct_id": nct_id,
                "title": title,
                "status": status,
                "phase": phase,
                "start_date": start_date,
                "completion_date": completion_date,
                "source_url": source_url
            }
            self.nodes["Phase"][phase] = {"name": phase}
            self._add_relationship(nct_id, "TRIAL_HAS_PHASE", phase, "Phase")

            for d in drugs:
                d_clean = d.strip()
                if d_clean:
                    self.nodes["Drug"][d_clean] = {"name": d_clean}
                    self._add_relationship(nct_id, "TRIAL_USES_DRUG", d_clean, "Drug")

            for c in conditions:
                c_clean = c.strip()
                if c_clean:
                    self.nodes["Condition"][c_clean] = {"name": c_clean}
                    self._add_relationship(nct_id, "TRIAL_STUDIES_CONDITION", c_clean, "Condition")

            for s in sponsors:
                s_clean = s.strip()
                if s_clean:
                    self.nodes["Sponsor"][s_clean] = {"name": s_clean}
                    self._add_relationship(nct_id, "TRIAL_HAS_SPONSOR", s_clean, "Sponsor")

            for i in interventions:
                i_clean = i.strip()
                if i_clean:
                    self.nodes["Intervention"][i_clean] = {"name": i_clean}
                    self._add_relationship(nct_id, "TRIAL_HAS_INTERVENTION", i_clean, "Intervention")

            created_trials += 1

        self._save_local_graph()
        return self.get_statistics()

    def _add_relationship(self, from_id: str, rel_type: str, to_id: str, to_type: str):
        rel = {
            "from": from_id,
            "type": rel_type,
            "to": to_id,
            "target_type": to_type
        }
        if rel not in self.relationships:
            self.relationships.append(rel)

    # Multi-hop query implementations
    def find_trials_by_drug_and_condition(self, drug_name: str, condition_name: str) -> List[Dict[str, Any]]:
        """Multi-hop search: Match ClinicalTrials studying Condition and using Drug."""
        if neo4j_client.is_connected:
            results = neo4j_client.execute_query(
                cypher_queries.FIND_TRIALS_BY_DRUG_AND_CONDITION,
                {"drug_name": drug_name, "condition_name": condition_name}
            )
            if results:
                return results

        # Local multi-hop evaluation
        drug_low = drug_name.lower()
        cond_low = condition_name.lower()

        # Find matching trial IDs that have both relationships
        matched_trials = []
        for nct_id, trial in self.nodes["ClinicalTrial"].items():
            trial_drugs = [
                r["to"] for r in self.relationships
                if r["from"] == nct_id and r["type"] == "TRIAL_USES_DRUG"
            ]
            trial_conds = [
                r["to"] for r in self.relationships
                if r["from"] == nct_id and r["type"] == "TRIAL_STUDIES_CONDITION"
            ]

            d_match = next((d for d in trial_drugs if drug_low in d.lower()), None)
            c_match = next((c for c in trial_conds if cond_low in c.lower()), None)

            if d_match and c_match:
                matched_trials.append({
                    "nct_id": nct_id,
                    "title": trial.get("title", ""),
                    "status": trial.get("status", "UNKNOWN"),
                    "phase": trial.get("phase", "N/A"),
                    "drug": d_match,
                    "condition": c_match,
                    "source_url": trial.get("source_url", f"https://clinicaltrials.gov/study/{nct_id}")
                })

        return matched_trials

    def find_trials_by_drug(self, drug_name: str) -> List[Dict[str, Any]]:
        """Retrieve trials linked to a drug."""
        if neo4j_client.is_connected:
            results = neo4j_client.execute_query(
                cypher_queries.FIND_TRIALS_BY_DRUG,
                {"drug_name": drug_name}
            )
            if results:
                return results

        d_low = drug_name.lower()
        matched = []
        for nct_id, trial in self.nodes["ClinicalTrial"].items():
            trial_drugs = [
                r["to"] for r in self.relationships
                if r["from"] == nct_id and r["type"] == "TRIAL_USES_DRUG"
            ]
            matched_drug = next((d for d in trial_drugs if d_low in d.lower()), None)
            if matched_drug:
                trial_conds = [
                    r["to"] for r in self.relationships
                    if r["from"] == nct_id and r["type"] == "TRIAL_STUDIES_CONDITION"
                ]
                matched.append({
                    "nct_id": nct_id,
                    "title": trial.get("title", ""),
                    "status": trial.get("status", "UNKNOWN"),
                    "phase": trial.get("phase", "N/A"),
                    "drug": matched_drug,
                    "conditions": trial_conds,
                    "source_url": trial.get("source_url", f"https://clinicaltrials.gov/study/{nct_id}")
                })
        return matched

    def find_trials_by_condition(self, condition_name: str) -> List[Dict[str, Any]]:
        """Retrieve trials linked to a condition."""
        if neo4j_client.is_connected:
            results = neo4j_client.execute_query(
                cypher_queries.FIND_TRIALS_BY_CONDITION,
                {"condition_name": condition_name}
            )
            if results:
                return results

        c_low = condition_name.lower()
        matched = []
        for nct_id, trial in self.nodes["ClinicalTrial"].items():
            trial_conds = [
                r["to"] for r in self.relationships
                if r["from"] == nct_id and r["type"] == "TRIAL_STUDIES_CONDITION"
            ]
            matched_cond = next((c for c in trial_conds if c_low in c.lower()), None)
            if matched_cond:
                trial_drugs = [
                    r["to"] for r in self.relationships
                    if r["from"] == nct_id and r["type"] == "TRIAL_USES_DRUG"
                ]
                matched.append({
                    "nct_id": nct_id,
                    "title": trial.get("title", ""),
                    "status": trial.get("status", "UNKNOWN"),
                    "phase": trial.get("phase", "N/A"),
                    "condition": matched_cond,
                    "drugs": trial_drugs,
                    "source_url": trial.get("source_url", f"https://clinicaltrials.gov/study/{nct_id}")
                })
        return matched

    def find_connected_trials(self, nct_id: str) -> List[Dict[str, Any]]:
        """Multi-hop query: Find trials connected through shared drugs or sponsors."""
        if neo4j_client.is_connected:
            results = neo4j_client.execute_query(
                cypher_queries.FIND_CONNECTED_TRIALS_BY_TRIAL,
                {"nct_id": nct_id}
            )
            if results:
                return results

        # Find drugs used by target trial
        target_drugs = [
            r["to"] for r in self.relationships
            if r["from"] == nct_id and r["type"] == "TRIAL_USES_DRUG"
        ]

        connected = []
        for other_nct, trial in self.nodes["ClinicalTrial"].items():
            if other_nct == nct_id:
                continue
            other_drugs = [
                r["to"] for r in self.relationships
                if r["from"] == other_nct and r["type"] == "TRIAL_USES_DRUG"
            ]
            shared = set(target_drugs).intersection(set(other_drugs))
            if shared:
                other_conds = [
                    r["to"] for r in self.relationships
                    if r["from"] == other_nct and r["type"] == "TRIAL_STUDIES_CONDITION"
                ]
                connected.append({
                    "connected_nct_id": other_nct,
                    "title": trial.get("title", ""),
                    "shared_drug": list(shared)[0],
                    "conditions": other_conds
                })
        return connected[:10]

    def get_subgraph(self, nct_id: str) -> Dict[str, Any]:
        """Return nodes and links for a specific clinical trial for graph visualization."""
        trial = self.nodes["ClinicalTrial"].get(nct_id)
        if not trial:
            return {"nodes": [], "links": []}

        graph_nodes = [{"id": nct_id, "label": nct_id, "type": "ClinicalTrial", "title": trial.get("title")}]
        graph_links = []

        for r in self.relationships:
            if r["from"] == nct_id:
                target_id = r["to"]
                target_type = r["target_type"]
                node_obj = {"id": target_id, "label": target_id, "type": target_type}
                if node_obj not in graph_nodes:
                    graph_nodes.append(node_obj)
                graph_links.append({"source": nct_id, "target": target_id, "relation": r["type"]})

        return {"nodes": graph_nodes, "links": graph_links}

    def get_statistics(self) -> Dict[str, int]:
        """Return total counts of all graph entities."""
        return {
            "total_trials": len(self.nodes["ClinicalTrial"]),
            "total_drugs": len(self.nodes["Drug"]),
            "total_conditions": len(self.nodes["Condition"]),
            "total_sponsors": len(self.nodes["Sponsor"]),
            "total_interventions": len(self.nodes["Intervention"]),
            "total_phases": len(self.nodes["Phase"]),
            "total_relationships": len(self.relationships)
        }


graph_builder = KnowledgeGraphBuilder()
