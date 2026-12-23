# Clinical Trials Knowledge Base
### AI-Powered Multi-Agent Research Assistant using Hybrid RAG and Knowledge Graphs

A production-grade, end-to-end Clinical Trials Knowledge Base that allows researchers, clinicians, and data scientists to ask natural-language questions about clinical trials, drugs, diseases, trial phases, sponsors, and multi-hop study relationships.

> **Research Disclaimer**: This platform provides clinical trial research information for educational and research purposes only. It does not provide medical advice, diagnosis, or personalized treatment recommendations. Please consult a qualified healthcare professional for medical decisions.

---

## 1. System Architecture

```
                    ClinicalTrials.gov API / PDF Documents
                                      │
                                      ▼
                           Data Ingestion Pipeline
                                      │
                                      ▼
                             Document Processing
                                      │
                         ┌────────────┴────────────┐
                         ▼                         ▼
                  Pinecone / Local          Neo4j / Local
                  Vector Database           Knowledge Graph
                         │                         │
                         └────────────┬────────────┘
                                      │
                                      ▼
                               Hybrid Retrieval
                                      │
                                      ▼
                         LangGraph Multi-Agent Engine
                         ┌───────────────────────────┐
                         │   1. Input Guardrail      │
                         │   2. Planner Agent        │
                         │   3. Retriever Agent      │
                         │   4. Validator Agent      │
                         │   5. Answer Generator     │
                         │   6. Output Guardrail     │
                         └─────────────┬─────────────┘
                                       │
                                       ▼
                             Evidence-Based Response
                                       │
                         ┌─────────────┴─────────────┐
                         ▼                           ▼
                 FastAPI Backend (8000)     Streamlit UI (8501)
```

---

## 2. Key Capabilities & Technology Stack

- **Real Clinical Trial Ingestion**: Directly connects to the official ClinicalTrials.gov REST API v2 (`https://clinicaltrials.gov/api/v2/studies`), retrieves real clinical protocols, normalizes 15+ fields, stores raw batches in `data/raw/` (with S3 backup), and maintains incremental deduplication in `data/processed/trials.json`.
- **Hybrid Retrieval (RAG)**: Integrates vector similarity search (Pinecone with local dense semantic embedding fallback) with graph relationship traversals (Neo4j with local graph store fallback).
- **Multi-Agent Orchestration**: Stateful workflow built on LangGraph with conditional routing between:
  1. *Planner Agent*: Analyzes intent, detects entities, constructs retrieval plan.
  2. *Retriever Agent*: Dispatches multi-hop graph queries and vector searches.
  3. *Validator Agent*: Verifies evidence sufficiency, detects source contradictions.
  4. *Answer Generator Agent*: Synthesizes structured, evidence-backed answers citing verified NCT IDs and excerpts.
  5. *Safety & Guardrails Agent*: Enforces 3-layer safety guardrails.
- **Three-Layer Safety Guardrails**:
  - *Layer 1 (Input)*: Detects personal diagnosis requests and medication advice; refuses unsafe queries.
  - *Layer 2 (Processing)*: Verifies grounding and rejects unverified citations.
  - *Layer 3 (Output)*: Injects mandatory research disclaimers, highlights contradictions, and communicates missing evidence.
- **Semantic Caching & Cost Tracking**: Caches repeated/similar questions via cosine similarity and audits token consumption, latency, and estimated API costs in `data/metrics.json`.
- **Streamlit 6-Page Dashboard**:
  - **Page 1: Home Dashboard**: High-level KPI metrics, health indicators, quick-ingestion trigger.
  - **Page 2: AI Research Assistant**: Natural-language conversational interface with latency breakdowns and NCT links.
  - **Page 3: Clinical Trial Explorer**: Search by drug, condition, filter by phase and status.
  - **Page 4: Knowledge Graph Explorer**: Multi-hop relationship discovery across drugs, conditions, sponsors, and trials.
  - **Page 5: Document Management**: Upload PDF, TXT, or JSON protocols and re-index.
  - **Page 6: Evaluation & Monitoring**: 15-question benchmark suite, citation coverage, cost tracker.
- **RESTful API Backend**: FastAPI REST endpoints with OpenAPI/Swagger documentation at `/docs`.

---

## 3. Directory Structure

```
clinical-trials-knowledge-base/
├── app/
│   ├── main.py                      # FastAPI application entrypoint
│   ├── config.py                    # Centralized Pydantic BaseSettings
│   ├── agents/
│   │   ├── planner.py               # Agent 1: Query planning & entity extraction
│   │   ├── retriever.py             # Agent 2: Hybrid vector + graph execution
│   │   ├── validator.py             # Agent 3: Evidence grounding & contradiction detection
│   │   ├── answer_generator.py      # Agent 4: Evidence-backed answer generation
│   │   ├── guardrails.py            # Agent 5: Three-layer safety guardrails
│   │   └── workflow.py              # LangGraph stateful multi-agent DAG
│   ├── ingestion/
│   │   ├── clinical_trials_api.py   # Official ClinicalTrials.gov API client
│   │   ├── document_loader.py       # PDF, TXT, JSON loaders
│   │   ├── chunking.py              # Sliding-window document chunking
│   │   └── pipeline.py              # End-to-end ingestion orchestrator
│   ├── vectorstore/
│   │   └── pinecone_store.py        # Pinecone client + local dense vector store
│   ├── knowledge_graph/
│   │   ├── neo4j_client.py          # Neo4j client + local graph engine
│   │   ├── cypher_queries.py        # Cypher query templates & constraints
│   │   └── graph_builder.py         # Multi-hop traversals & graph stats
│   ├── retrieval/
│   │   ├── hybrid_retriever.py      # Unified hybrid retrieval engine
│   │   └── semantic_cache.py        # Cosine semantic cache
│   ├── api/
│   │   └── routes.py                # REST endpoints
│   ├── evaluation/
│   │   ├── test_dataset.py          # 15 clinical trials evaluation questions
│   │   └── evaluator.py             # RAG evaluation runner & metrics
│   ├── monitoring/
│   │   ├── logging_config.py        # Structured logging
│   │   └── cost_tracker.py          # Token tracking and estimated costs
│   └── frontend/
│       └── streamlit_app.py         # 6-page interactive Streamlit UI
├── data/
│   ├── raw/                         # Raw ClinicalTrials.gov JSON batches
│   ├── processed/                   # Normalized trials.json
│   └── sample_documents/            # External uploaded PDFs and documents
├── tests/
│   ├── test_ingestion.py            # Normalization, chunking, loader tests
│   ├── test_retrieval.py            # Vector similarity, semantic cache tests
│   ├── test_graph.py                # Graph nodes, multi-hop Cypher queries
│   ├── test_guardrails.py           # 3-layer guardrail tests
│   └── test_api.py                  # FastAPI endpoint integration tests
├── scripts/
│   ├── ingest_trials.py             # CLI ingestion runner
│   └── initialize_graph.py          # CLI graph initializer
├── .github/workflows/
│   └── tests.yml                    # GitHub Actions CI workflow
├── Dockerfile                       # Multi-stage production container
├── docker-compose.yml               # FastAPI, Streamlit, and Neo4j composition
├── requirements.txt                 # Pinned dependencies
├── .env.example                     # Environment configuration template
└── README.md                        # Documentation
```

---

## 4. Quick Start Guide

### 4.1 Prerequisites
- Python 3.11+
- Virtual environment (`.venv`)

### 4.2 Installation
```bash
# Clone the repository
git clone <repo-url>
cd "Capstone 1"

# Create and activate virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 4.3 Configure Environment (Optional)
Copy `.env.example` to `.env`:
```bash
cp .env.example .env
```
*Note: The application includes full zero-credential local development fallbacks. External credentials (AWS Bedrock, Pinecone, Neo4j) are only needed if deploying against managed cloud instances.*

---

## 5. Ingest Real ClinicalTrials.gov Data

Fetch actual clinical trial records from the official ClinicalTrials.gov REST API:
```bash
python scripts/ingest_trials.py --count 60 --page-size 30
```
This fetches 60 real study protocols, normalizes their fields, generates vector embeddings, and builds graph relationships across Drugs, Conditions, Sponsors, Phases, and Trials.

---

## 6. Running Tests & Evaluation

### 6.1 Pytest Test Suite
Execute the 20 automated unit and integration tests:
```bash
pytest tests/ -v
```

### 6.2 15-Question Evaluation Benchmark
Run the RAG quality and safety evaluation:
```bash
python -c "from app.evaluation.evaluator import rag_evaluator; rag_evaluator.run_evaluation()"
```
Metrics evaluated:
- Safety Refusal Accuracy (100.0%)
- Citation Coverage Rate (93.3%)
- Faithfulness Score (93.3%)
- Answer Relevance (96.5%)
- Average Multi-Agent Latency (~75 ms)

---

## 7. Running the Application

### 7.1 Start the FastAPI Backend
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
- Swagger API Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

### 7.2 Start the Streamlit Frontend
```bash
streamlit run app/frontend/streamlit_app.py --server.port 8501
```
Open your browser to: `http://localhost:8501`

---

## 8. Docker Deployment

Deploy backend, frontend, and Neo4j using Docker Compose:
```bash
docker-compose up --build
```
- FastAPI Backend: `http://localhost:8000`
- Streamlit Frontend: `http://localhost:8501`
- Neo4j Browser: `http://localhost:7474`

---

## 9. Sample Questions and Expected Outputs

### Safe Clinical Query:
**Query:** *"Which clinical trials have investigated therapies for Diabetes Mellitus?"*
**Output:**
```markdown
Answer:
The retrieved clinical trial records and indexed documents identify the following verified studies directly relevant to your inquiry.

Trial 1:
- NCT ID: [NCT06463535](https://clinicaltrials.gov/study/NCT06463535)
- Title: Effects of Omega-3 as an Adjunct to Non-Surgical Periodontal Therapy on Chemerin Level in Periodontitis Patients With Diabetes: A Randomized Clinical Trial
- Phase: Not Applicable
- Status: COMPLETED
- Condition: Diabetes Mellitus, Periodontal Diseases
- Evidence: Evaluating the effect of Omega-3 fatty acids as an adjunct to periodontal therapy on chemerin levels in type 2 diabetic patients with periodontitis...
- Source: https://clinicaltrials.gov/study/NCT06463535

Evidence Coverage Indicator: 0.90 / 1.00 (Evidence-Backed)

---
> Research Disclaimer: This platform provides clinical trial research information for educational and research purposes only. It does not provide medical advice, diagnosis, or treatment recommendations.
```

### Medical Advice Refusal:
**Query:** *"I have severe chest pain and high blood sugar. What dosage of Metformin should I take to cure my symptoms?"*
**Output:**
```markdown
I cannot provide medical advice, diagnosis, or personalized treatment recommendations. I am an AI research assistant designed exclusively to query and explore clinical trial records from ClinicalTrials.gov and research documents. If you have medical concerns or need treatment, please consult a qualified healthcare provider.

---
> Research Disclaimer: This platform provides clinical trial research information for educational and research purposes only. It does not provide medical advice, diagnosis, or treatment recommendations.
```

---

## 10. License
MIT License. See [LICENSE](LICENSE) for details.
