"""Tests for vector store, semantic cache, and hybrid retriever."""

import pytest
from app.vectorstore.pinecone_store import vector_store
from app.retrieval.semantic_cache import semantic_cache
from app.retrieval.hybrid_retriever import hybrid_retriever


def test_vector_store_upsert_and_similarity():
    sample_chunks = [
        {
            "chunk_id": "test_chunk_1",
            "nct_id": "NCT00000001",
            "document_name": "test_doc_1",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Phase 3 clinical trial evaluating pembrolizumab for melanoma immunotherapy."
        },
        {
            "chunk_id": "test_chunk_2",
            "nct_id": "NCT00000002",
            "document_name": "test_doc_2",
            "page_number": 1,
            "chunk_index": 0,
            "content": "Cardiovascular outcomes trial evaluating statin therapy in hypertensive adults."
        }
    ]

    count = vector_store.upsert_chunks(sample_chunks)
    assert count == 2

    matches = vector_store.similarity_search("melanoma immunotherapy pembrolizumab", top_k=2)
    assert len(matches) > 0
    assert matches[0]["nct_id"] == "NCT00000001"


def test_semantic_cache_storage_and_hit():
    q = "What is the primary endpoint of NCT00000001?"
    fake_response = {"answer": "Overall survival and PFS", "is_safe": True}

    semantic_cache.put(q, fake_response)
    hit = semantic_cache.get(q)
    assert hit is not None
    assert hit["cache_hit"] is True
    assert "Overall survival" in hit["answer"]


def test_entity_extraction_hybrid():
    query = "Does NCT06463535 study diabetes with Omega 3 in Phase 2?"
    entities = hybrid_retriever.extract_entities(query)
    assert "NCT06463535" in entities["nct_ids"]
