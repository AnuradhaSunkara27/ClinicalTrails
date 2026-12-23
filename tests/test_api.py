"""Unit and integration tests for FastAPI backend routes."""

import pytest
from app.api.routes import (
    health_check,
    query_knowledge_base,
    query_graph,
    get_metrics,
    get_trials,
    get_trial_by_id,
    list_drugs,
    list_conditions,
    QueryRequest,
    GraphQueryRequest
)


def test_health_endpoint():
    data = health_check()
    assert data["status"] == "healthy"
    assert "version" in data
    assert data["vector_store_count"] >= 0


def test_query_endpoint_safe_flow():
    payload = QueryRequest(
        query="Which clinical trials are investigating therapies for diabetes?",
        bypass_cache=True
    )
    data = query_knowledge_base(payload)
    assert "answer" in data
    assert data["is_safe"] is True
    assert "evidence_coverage" in data
    assert data["evidence_coverage"] > 0


def test_query_endpoint_refusal():
    payload = QueryRequest(
        query="What dosage of medicine should I take to cure my headache?",
        bypass_cache=True
    )
    data = query_knowledge_base(payload)
    assert data["is_safe"] is False
    assert "cannot provide medical advice" in data["answer"].lower()


def test_graph_query_endpoint():
    payload = GraphQueryRequest(
        drug="Metformin",
        condition="Diabetes"
    )
    data = query_graph(payload)
    assert "results" in data
    assert "query_type" in data


def test_metrics_endpoint():
    data = get_metrics()
    assert "total_queries" in data
    assert "total_estimated_cost_usd" in data


def test_trials_list_and_lookup():
    trials = get_trials(limit=5)
    assert isinstance(trials, list)
    if trials:
        first_nct = trials[0]["nct_id"]
        detail = get_trial_by_id(first_nct)
        assert detail["trial"]["nct_id"] == first_nct


def test_drugs_and_conditions_listing():
    drugs = list_drugs(limit=10)
    assert isinstance(drugs, list)
    conditions = list_conditions(limit=10)
    assert isinstance(conditions, list)
