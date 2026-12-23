"""Reusable Cypher query definitions for Clinical Trials Knowledge Graph."""

# Constraint & Index Setup
CREATE_CONSTRAINTS = [
    "CREATE CONSTRAINT IF NOT EXISTS FOR (t:ClinicalTrial) REQUIRE t.nct_id IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (c:Condition) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (s:Sponsor) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (i:Intervention) REQUIRE i.name IS UNIQUE",
    "CREATE CONSTRAINT IF NOT EXISTS FOR (p:Phase) REQUIRE p.name IS UNIQUE",
]

# Ingestion Cypher
UPSERT_TRIAL_GRAPH = """
MERGE (t:ClinicalTrial {nct_id: $nct_id})
SET t.title = $title,
    t.status = $status,
    t.phase = $phase,
    t.start_date = $start_date,
    t.completion_date = $completion_date,
    t.source_url = $source_url

MERGE (p:Phase {name: $phase})
MERGE (t)-[:TRIAL_HAS_PHASE]->(p)

FOREACH (drug_name IN $drugs |
    MERGE (d:Drug {name: drug_name})
    MERGE (t)-[:TRIAL_USES_DRUG]->(d)
)

FOREACH (cond_name IN $conditions |
    MERGE (c:Condition {name: cond_name})
    MERGE (t)-[:TRIAL_STUDIES_CONDITION]->(c)
)

FOREACH (sponsor_name IN $sponsors |
    MERGE (s:Sponsor {name: sponsor_name})
    MERGE (t)-[:TRIAL_HAS_SPONSOR]->(s)
)

FOREACH (interv_name IN $interventions |
    MERGE (i:Intervention {name: interv_name})
    MERGE (t)-[:TRIAL_HAS_INTERVENTION]->(i)
)
"""

# Reusable Multi-hop Queries

FIND_TRIALS_BY_DRUG_AND_CONDITION = """
MATCH (t:ClinicalTrial)-[:TRIAL_USES_DRUG]->(d:Drug)
MATCH (t)-[:TRIAL_STUDIES_CONDITION]->(c:Condition)
WHERE toLower(d.name) CONTAINS toLower($drug_name)
  AND toLower(c.name) CONTAINS toLower($condition_name)
RETURN t.nct_id AS nct_id, t.title AS title, t.status AS status, t.phase AS phase,
       d.name AS drug, c.name AS condition, t.source_url AS source_url
LIMIT 20
"""

FIND_TRIALS_BY_DRUG = """
MATCH (t:ClinicalTrial)-[:TRIAL_USES_DRUG]->(d:Drug)
WHERE toLower(d.name) CONTAINS toLower($drug_name)
OPTIONAL MATCH (t)-[:TRIAL_STUDIES_CONDITION]->(c:Condition)
RETURN t.nct_id AS nct_id, t.title AS title, t.status AS status, t.phase AS phase,
       d.name AS drug, collect(DISTINCT c.name) AS conditions, t.source_url AS source_url
LIMIT 20
"""

FIND_TRIALS_BY_CONDITION = """
MATCH (t:ClinicalTrial)-[:TRIAL_STUDIES_CONDITION]->(c:Condition)
WHERE toLower(c.name) CONTAINS toLower($condition_name)
OPTIONAL MATCH (t)-[:TRIAL_USES_DRUG]->(d:Drug)
RETURN t.nct_id AS nct_id, t.title AS title, t.status AS status, t.phase AS phase,
       c.name AS condition, collect(DISTINCT d.name) AS drugs, t.source_url AS source_url
LIMIT 20
"""

FIND_CONNECTED_TRIALS_BY_TRIAL = """
MATCH (t1:ClinicalTrial {nct_id: $nct_id})-[:TRIAL_USES_DRUG]->(d:Drug)<-[:TRIAL_USES_DRUG]-(t2:ClinicalTrial)
WHERE t1 <> t2
OPTIONAL MATCH (t2)-[:TRIAL_STUDIES_CONDITION]->(c:Condition)
RETURN t2.nct_id AS connected_nct_id, t2.title AS title, d.name AS shared_drug,
       collect(DISTINCT c.name) AS conditions
LIMIT 10
"""

GET_GRAPH_STATISTICS = """
MATCH (t:ClinicalTrial) WITH count(t) AS total_trials
MATCH (d:Drug) WITH total_trials, count(d) AS total_drugs
MATCH (c:Condition) WITH total_trials, total_drugs, count(c) AS total_conditions
MATCH (s:Sponsor) WITH total_trials, total_drugs, total_conditions, count(s) AS total_sponsors
MATCH (p:Phase) WITH total_trials, total_drugs, total_conditions, total_sponsors, count(p) AS total_phases
RETURN total_trials, total_drugs, total_conditions, total_sponsors, total_phases
"""
