"""Tests for document loading, chunking, and API normalization."""

import pytest
from app.ingestion.clinical_trials_api import ClinicalTrialsAPIClient
from app.ingestion.document_loader import document_loader
from app.ingestion.chunking import chunker


def test_study_normalization():
    client = ClinicalTrialsAPIClient()
    mock_raw = {
        "protocolSection": {
            "identificationModule": {
                "nctId": "NCT01234567",
                "briefTitle": "Phase 2 Study of Drug X in Type 2 Diabetes"
            },
            "statusModule": {
                "overallStatus": "RECRUITING",
                "startDateStruct": {"date": "2024-01-01"},
                "completionDateStruct": {"date": "2026-12-31"}
            },
            "designModule": {
                "phases": ["PHASE2"]
            },
            "conditionsModule": {
                "conditions": ["Diabetes Mellitus, Type 2"]
            },
            "armsInterventionsModule": {
                "interventions": [
                    {"type": "DRUG", "name": "Drug X", "description": "100mg oral daily"}
                ]
            },
            "sponsorCollaboratorsModule": {
                "leadSponsor": {"name": "Global Health Institute"}
            },
            "descriptionModule": {
                "briefSummary": "Evaluating efficacy of Drug X in type 2 diabetes patients."
            },
            "eligibilityModule": {
                "eligibilityCriteria": "Inclusion: Age 18-65, HbA1c > 7.0%"
            }
        }
    }

    norm = client.normalize_study(mock_raw)
    assert norm["nct_id"] == "NCT01234567"
    assert "Drug X" in norm["drugs"]
    assert "Diabetes Mellitus, Type 2" in norm["conditions"]
    assert norm["lead_sponsor"] == "Global Health Institute"
    assert norm["status"] == "RECRUITING"
    assert norm["phase"] == "PHASE2"


def test_chunking_overlap():
    pages = [{
        "nct_id": "NCT09999999",
        "document_name": "sample_protocol.txt",
        "page_number": 1,
        "content": "Word " * 200
    }]
    chunks = chunker.chunk_pages(pages)
    assert len(chunks) >= 1
    for c in chunks:
        assert "chunk_id" in c
        assert c["nct_id"] == "NCT09999999"
        assert len(c["content"]) > 0


def test_text_document_loader(tmp_path):
    test_file = tmp_path / "trial_notes.txt"
    test_file.write_text("Clinical Trial Notes: Investigating new oncology biomarker.")
    docs = document_loader.load_document(str(test_file), nct_id="NCT08888888")
    assert len(docs) == 1
    assert "oncology biomarker" in docs[0]["content"]
    assert docs[0]["nct_id"] == "NCT08888888"
