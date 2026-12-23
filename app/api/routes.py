"""FastAPI REST API Routes for Clinical Trials Knowledge Base."""

import json
import shutil
from pathlib import Path
from typing import List, Dict, Any, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Query
from pydantic import BaseModel, Field

from app.config import settings
from app.ingestion.pipeline import ingestion_pipeline
from app.agents.workflow import execute_query
from app.knowledge_graph.graph_builder import graph_builder
from app.vectorstore.pinecone_store import vector_store
from app.monitoring.cost_tracker import cost_tracker
from app.evaluation.evaluator import rag_evaluator
from app.monitoring.logging_config import logger

router = APIRouter()


# Pydantic Schemas
class QueryRequest(BaseModel):
    query: str = Field(..., description="Natural language question about clinical trials, drugs, conditions")
    bypass_cache: bool = Field(default=False, description="Optionally bypass semantic cache")


class GraphQueryRequest(BaseModel):
    drug: Optional[str] = Field(default=None, description="Drug name to search in knowledge graph")
    condition: Optional[str] = Field(default=None, description="Condition name to search in knowledge graph")
    nct_id: Optional[str] = Field(default=None, description="Clinical trial NCT ID to find connections for")


class IngestTrialsRequest(BaseModel):
    count: int = Field(default=50, ge=1, le=500, description="Number of trials to retrieve from ClinicalTrials.gov")
    page_size: int = Field(default=30, ge=1, le=100)
    condition: Optional[str] = Field(default=None, description="Optional condition filter")
    term: Optional[str] = Field(default=None, description="Optional search term")


# 1. GET /health
@router.get("/health", tags=["System"])
def health_check() -> Dict[str, Any]:
    """Return system status, database states, and active configurations."""
    stats = graph_builder.get_statistics()
    return {
        "status": "healthy",
        "app_name": settings.APP_NAME,
        "version": settings.VERSION,
        "environment": settings.ENVIRONMENT,
        "vector_store_count": vector_store.count(),
        "graph_statistics": stats,
        "aws_configured": bool(settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY),
        "pinecone_configured": bool(settings.PINECONE_API_KEY),
        "neo4j_configured": bool(settings.NEO4J_URI)
    }


# 2. POST /ingest/trials
@router.post("/ingest/trials", tags=["Ingestion"])
def ingest_trials(payload: IngestTrialsRequest) -> Dict[str, Any]:
    """Ingest real clinical trials from the official ClinicalTrials.gov API."""
    try:
        result = ingestion_pipeline.run_trial_ingestion(
            page_size=payload.page_size,
            max_records=payload.count,
            query_condition=payload.condition,
            query_term=payload.term
        )
        return result
    except Exception as e:
        logger.error(f"Error ingesting trials: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 3. POST /ingest/documents
@router.post("/ingest/documents", tags=["Ingestion"])
async def ingest_document(
    file: UploadFile = File(...),
    nct_id: str = Form("GENERAL")
) -> Dict[str, Any]:
    """Upload and index a PDF, TXT, or JSON document into the vector store."""
    try:
        file_ext = Path(file.filename).suffix.lower()
        if file_ext not in [".pdf", ".txt", ".json", ".md"]:
            raise HTTPException(status_code=400, detail="Only .pdf, .txt, .json, and .md files are supported.")

        temp_path = settings.DATA_DIR / "sample_documents" / file.filename
        temp_path.parent.mkdir(parents=True, exist_ok=True)
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        result = ingestion_pipeline.ingest_document(str(temp_path), nct_id=nct_id)
        return result
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error ingesting uploaded document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 4. POST /query
@router.post("/query", tags=["AI Research Assistant"])
def query_knowledge_base(payload: QueryRequest) -> Dict[str, Any]:
    """Ask a natural-language research question handled by the Multi-Agent LangGraph workflow."""
    try:
        response = execute_query(payload.query, bypass_cache=payload.bypass_cache)
        return response
    except Exception as e:
        logger.error(f"Error executing multi-agent query: {e}")
        raise HTTPException(status_code=500, detail=f"Query execution error: {str(e)}")


# 5. POST /query/graph
@router.post("/query/graph", tags=["Knowledge Graph"])
def query_graph(payload: GraphQueryRequest) -> Dict[str, Any]:
    """Execute targeted multi-hop queries directly on the Knowledge Graph."""
    try:
        if payload.drug and payload.condition:
            trials = graph_builder.find_trials_by_drug_and_condition(payload.drug, payload.condition)
            query_type = "drug_and_condition_multi_hop"
        elif payload.drug:
            trials = graph_builder.find_trials_by_drug(payload.drug)
            query_type = "drug_lookup"
        elif payload.condition:
            trials = graph_builder.find_trials_by_condition(payload.condition)
            query_type = "condition_lookup"
        elif payload.nct_id:
            trials = graph_builder.find_connected_trials(payload.nct_id)
            query_type = "connected_trials_lookup"
        else:
            raise HTTPException(status_code=400, detail="Please provide at least a drug, condition, or nct_id.")

        return {
            "query_type": query_type,
            "count": len(trials),
            "results": trials
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Graph query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 6. GET /trials
@router.get("/trials", tags=["Clinical Trials"])
def get_trials(
    status: Optional[str] = None,
    phase: Optional[str] = None,
    limit: int = Query(default=20, ge=1, le=100)
) -> List[Dict[str, Any]]:
    """Retrieve normalized clinical trial records with filtering."""
    trials_file = settings.PROCESSED_DATA_DIR / "trials.json"
    if not trials_file.exists():
        return []

    try:
        with open(trials_file, "r", encoding="utf-8") as f:
            all_trials: List[Dict[str, Any]] = json.load(f)

        filtered = all_trials
        if status:
            filtered = [t for t in filtered if status.lower() in t.get("status", "").lower()]
        if phase:
            filtered = [t for t in filtered if phase.lower() in t.get("phase", "").lower()]

        return filtered[:limit]
    except Exception as e:
        logger.error(f"Error reading trials: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 7. GET /trials/{nct_id}
@router.get("/trials/{nct_id}", tags=["Clinical Trials"])
def get_trial_by_id(nct_id: str) -> Dict[str, Any]:
    """Retrieve a single clinical trial record by NCT identifier."""
    trials_file = settings.PROCESSED_DATA_DIR / "trials.json"
    if not trials_file.exists():
        raise HTTPException(status_code=404, detail="No trials ingested yet.")

    try:
        with open(trials_file, "r", encoding="utf-8") as f:
            all_trials = json.load(f)

        trial = next((t for t in all_trials if t["nct_id"].upper() == nct_id.upper()), None)
        if not trial:
            raise HTTPException(status_code=404, detail=f"Trial {nct_id} not found.")

        # Attach graph connections and subgraph
        connected = graph_builder.find_connected_trials(nct_id)
        subgraph = graph_builder.get_subgraph(nct_id)

        return {
            "trial": trial,
            "connected_trials": connected,
            "subgraph": subgraph
        }
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching trial {nct_id}: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 8. GET /drugs
@router.get("/drugs", tags=["Knowledge Graph"])
def list_drugs(limit: int = Query(default=100, ge=1, le=500)) -> List[str]:
    """List all unique drugs indexed in the Knowledge Graph."""
    drugs = list(graph_builder.nodes.get("Drug", {}).keys())
    return sorted(drugs)[:limit]


# 9. GET /conditions
@router.get("/conditions", tags=["Knowledge Graph"])
def list_conditions(limit: int = Query(default=100, ge=1, le=500)) -> List[str]:
    """List all unique conditions indexed in the Knowledge Graph."""
    conditions = list(graph_builder.nodes.get("Condition", {}).keys())
    return sorted(conditions)[:limit]


# 10. GET /metrics
@router.get("/metrics", tags=["Evaluation & Monitoring"])
def get_metrics() -> Dict[str, Any]:
    """Retrieve system usage metrics, token counts, and cost estimates."""
    return cost_tracker.get_summary()


# 11. GET /evaluation/results
@router.get("/evaluation/results", tags=["Evaluation & Monitoring"])
def get_evaluation_results() -> Dict[str, Any]:
    """Retrieve latest RAG evaluation and regression test benchmark results."""
    return rag_evaluator.get_latest_results()
