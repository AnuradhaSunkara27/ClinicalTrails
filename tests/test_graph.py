"""Tests for Knowledge Graph construction and multi-hop traversals."""

import pytest
from app.knowledge_graph.graph_builder import graph_builder


def test_graph_node_and_relationship_creation():
    mock_records = [
        {
            "nct_id": "NCT07777777",
            "title": "Study of Metformin in Metabolic Syndrome",
            "status": "COMPLETED",
            "phase": "Phase 3",
            "drugs": ["Metformin"],
            "conditions": ["Metabolic Syndrome", "Diabetes"],
            "sponsors": ["Mayo Clinic"],
            "interventions": ["Metformin 500mg"]
        },
        {
            "nct_id": "NCT08888888",
            "title": "Comparative Study of Metformin in PCOS",
            "status": "RECRUITING",
            "phase": "Phase 2",
            "drugs": ["Metformin"],
            "conditions": ["Polycystic Ovary Syndrome"],
            "sponsors": ["Johns Hopkins"],
            "interventions": ["Metformin Extended Release"]
        }
    ]

    stats = graph_builder.build_from_records(mock_records)
    assert stats["total_trials"] >= 2
    assert "Metformin" in graph_builder.nodes["Drug"]
    assert "Metabolic Syndrome" in graph_builder.nodes["Condition"]


def test_multi_hop_query():
    # Multi-hop query: find trials studying Diabetes and using Metformin
    results = graph_builder.find_trials_by_drug_and_condition("Metformin", "Diabetes")
    assert len(results) >= 1
    assert any(r["nct_id"] == "NCT07777777" for r in results)


def test_connected_trials():
    # Find trials connected through shared drug Metformin
    connected = graph_builder.find_connected_trials("NCT07777777")
    assert len(connected) >= 1
    assert any(c["connected_nct_id"] == "NCT08888888" for c in connected)
