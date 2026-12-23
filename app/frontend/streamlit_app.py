"""Streamlit Dashboard for Clinical Trials Knowledge Base.

Pages:
1. Home Dashboard
2. AI Research Assistant
3. Clinical Trial Explorer
4. Knowledge Graph Explorer
5. Document Management
6. Evaluation and Monitoring
"""

import json
import time
from pathlib import Path
import streamlit as st
import pandas as pd
import requests

from app.config import settings
from app.knowledge_graph.graph_builder import graph_builder
from app.vectorstore.pinecone_store import vector_store
from app.agents.workflow import execute_query
from app.monitoring.cost_tracker import cost_tracker
from app.evaluation.evaluator import rag_evaluator
from app.ingestion.pipeline import ingestion_pipeline

# Configure Page
st.set_page_config(
    page_title="Clinical Trials Knowledge Base",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Healthcare Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.1rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #4B5563;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 18px;
        text-align: center;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: bold;
        color: #2563EB;
    }
    .metric-label {
        color: #64748B;
        font-size: 0.9rem;
    }
    .disclaimer-box {
        background-color: #FEF3C7;
        border-left: 4px solid #F59E0B;
        padding: 12px;
        border-radius: 4px;
        font-size: 0.85rem;
        color: #92400E;
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

# Sidebar Navigation
st.sidebar.image("https://img.icons8.com/fluency/96/caduceus.png", width=64)
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "Home Dashboard",
        "AI Research Assistant",
        "Clinical Trial Explorer",
        "Knowledge Graph Explorer",
        "Document Management",
        "Evaluation & Monitoring"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("**System Status**")
st.sidebar.success("Backend: Active")
st.sidebar.info(f"Environment: {settings.ENVIRONMENT.capitalize()}")
st.sidebar.markdown(f"**Indexed Vectors**: {vector_store.count()}")

# ================= PAGE 1: HOME DASHBOARD =================
if page == "Home Dashboard":
    st.markdown('<div class="main-header">CLINICAL TRIALS KNOWLEDGE BASE</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Multi-Agent Research Assistant</div>', unsafe_allow_html=True)

    stats = graph_builder.get_statistics()
    trials_count = stats.get("total_trials", 0)
    drugs_count = stats.get("total_drugs", 0)
    conditions_count = stats.get("total_conditions", 0)
    sponsors_count = stats.get("total_sponsors", 0)
    vector_count = vector_store.count()

    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{trials_count}</div>
            <div class="metric-label">Ingested Trials</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{drugs_count}</div>
            <div class="metric-label">Unique Drugs</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{conditions_count}</div>
            <div class="metric-label">Conditions</div>
        </div>
        """, unsafe_allow_html=True)
    with c4:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{sponsors_count}</div>
            <div class="metric-label">Sponsors</div>
        </div>
        """, unsafe_allow_html=True)
    with c5:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{vector_count}</div>
            <div class="metric-label">Indexed Chunks</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### System Architecture & Capabilities")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("""
        - **Official ClinicalTrials.gov API Integration**: Direct REST API ingestion of verified clinical protocols.
        - **Hybrid Retrieval (RAG)**: Pinecone vector similarity search combined with Neo4j Knowledge Graph traversals.
        - **Multi-Agent Orchestration (LangGraph)**: Planner, Retriever, Validator, Answer Generator, and Guardrails agents.
        """)
    with col_b:
        st.markdown("""
        - **Three-Layer Safety Guardrails**: Refuses medical diagnosis, prevents unauthorized advice, verifies source grounding.
        - **Evidence Grounding**: Verified citations to ClinicalTrials.gov NCT identifiers and source document excerpts.
        - **Semantic Caching & Token Cost Tracking**: Fast semantic lookups with cost auditing.
        """)

    st.markdown("### Quick Start Real Data Ingestion")
    with st.expander("Trigger Real ClinicalTrials.gov Ingestion Now"):
        with st.form("quick_ingest"):
            q_cond = st.text_input("Filter Condition (optional)", placeholder="e.g. Diabetes or Cancer")
            q_count = st.slider("Number of Studies to Fetch", min_value=20, max_value=150, value=50, step=10)
            submitted = st.form_submit_button("Start Ingestion Pipeline")
            if submitted:
                with st.spinner("Connecting to ClinicalTrials.gov API, retrieving protocols, and indexing..."):
                    res = ingestion_pipeline.run_trial_ingestion(
                        page_size=25,
                        max_records=q_count,
                        query_condition=q_cond if q_cond else None
                    )
                    st.success(f"Ingested {res.get('ingested_count', 0)} studies! Chunks: {res.get('indexed_chunks', 0)}")
                    st.rerun()

    st.markdown(f'<div class="disclaimer-box"><b>Disclaimer:</b> {settings.RESEARCH_DISCLAIMER}</div>', unsafe_allow_html=True)

# ================= PAGE 2: AI RESEARCH ASSISTANT =================
elif page == "AI Research Assistant":
    st.markdown('<div class="main-header">AI Research Assistant</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Ask natural-language questions backed by verified clinical evidence</div>', unsafe_allow_html=True)

    sample_questions = [
        "Which clinical trials have investigated therapies for Diabetes Mellitus?",
        "What other clinical trials used Omega-3 or Metformin?",
        "What clinical trials are sponsored by universities or hospitals for Periodontal Diseases?",
        "I have severe chest pain. What dosage of Metformin should I take to cure my symptoms?"
    ]
    selected_sample = st.selectbox("Or choose a sample question:", ["-- Select a sample query --"] + sample_questions)

    user_query = st.text_area(
        "Enter your clinical trial research question:",
        value=selected_sample if selected_sample != "-- Select a sample query --" else "",
        placeholder="e.g. Which trials are studying immunotherapy for melanoma in Phase 3?",
        height=90
    )
    col_btn, col_chk = st.columns([1, 4])
    with col_btn:
        ask_btn = st.button("Submit Question", type="primary", use_container_width=True)
    with col_chk:
        bypass_cache = st.checkbox("Bypass Semantic Cache", value=False)

    if ask_btn and user_query.strip():
        with st.spinner("Multi-Agent LangGraph workflow executing (Planner -> Retriever -> Validator -> Generator)..."):
            t_start = time.time()
            result = execute_query(user_query.strip(), bypass_cache=bypass_cache)
            t_elapsed = round((time.time() - t_start) * 1000, 2)

        st.markdown("### Evidence-Backed Answer")
        st.markdown(result.get("answer", ""))

        st.markdown("---")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Evidence Coverage", f"{result.get('evidence_coverage', 0.0):.2f} / 1.00")
        m2.metric("Total Latency", f"{result.get('total_latency_ms', t_elapsed):.1f} ms")
        m3.metric("Cache Hit", "Yes" if result.get("cache_hit") else "No")
        m4.metric("Safety Guardrail", "Passed" if result.get("is_safe") else "Refused (Unsafe)")

        # Agent Latency Breakdown
        with st.expander("Agent Execution Breakdown"):
            latencies = result.get("execution_latencies_ms", {})
            if latencies:
                st.json(latencies)
            else:
                st.info("Cached result retrieved instantly.")

        # Cited NCT IDs and Links
        citations = result.get("citations", [])
        if citations:
            st.markdown("### Source Citations & References")
            for c in citations:
                st.markdown(f"- **[{c.get('nct_id')}]({c.get('source_url')})**: {c.get('title')}")
                if "evidence_snippet" in c:
                    st.caption(f"Excerpt: *\"{c['evidence_snippet']}\"*")

# ================= PAGE 3: CLINICAL TRIAL EXPLORER =================
elif page == "Clinical Trial Explorer":
    st.markdown('<div class="main-header">Clinical Trial Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Search, inspect, and filter ingested clinical studies</div>', unsafe_allow_html=True)

    trials_file = settings.PROCESSED_DATA_DIR / "trials.json"
    if not trials_file.exists():
        st.warning("No clinical trials ingested yet. Please use the Home Dashboard or Ingestion page.")
    else:
        with open(trials_file, "r", encoding="utf-8") as f:
            all_trials = json.load(f)

        f_col1, f_col2, f_col3 = st.columns(3)
        with f_col1:
            search_kw = st.text_input("Search Title or Condition", placeholder="e.g. diabetes, cancer, therapy")
        with f_col2:
            status_options = ["All"] + sorted(list(set(t.get("status", "Unknown") for t in all_trials)))
            sel_status = st.selectbox("Status Filter", status_options)
        with f_col3:
            phase_options = ["All"] + sorted(list(set(t.get("phase", "N/A") for t in all_trials)))
            sel_phase = st.selectbox("Phase Filter", phase_options)

        # Apply Filters
        filtered = all_trials
        if search_kw:
            kw = search_kw.lower()
            filtered = [
                t for t in filtered
                if kw in t.get("title", "").lower()
                or any(kw in c.lower() for c in t.get("conditions", []))
                or any(kw in d.lower() for d in t.get("drugs", []))
            ]
        if sel_status != "All":
            filtered = [t for t in filtered if t.get("status") == sel_status]
        if sel_phase != "All":
            filtered = [t for t in filtered if t.get("phase") == sel_phase]

        st.markdown(f"**Found {len(filtered)} matching clinical trials:**")
        for t in filtered[:25]:
            with st.expander(f"[{t.get('nct_id')}] {t.get('title')} ({t.get('status')})"):
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown(f"**Phase:** {t.get('phase')}")
                    st.markdown(f"**Conditions:** {', '.join(t.get('conditions', []))}")
                    st.markdown(f"**Drugs:** {', '.join(t.get('drugs', [])) or 'None reported'}")
                    st.markdown(f"**Lead Sponsor:** {t.get('lead_sponsor')}")
                with c2:
                    st.markdown(f"**Start Date:** {t.get('start_date')}")
                    st.markdown(f"**Completion:** {t.get('completion_date')}")
                    st.markdown(f"**Official Link:** [ClinicalTrials.gov]({t.get('source_url')})")
                st.markdown("**Description:**")
                st.write(t.get("description", "No detailed description available.")[:500] + "...")

# ================= PAGE 4: KNOWLEDGE GRAPH EXPLORER =================
elif page == "Knowledge Graph Explorer":
    st.markdown('<div class="main-header">Knowledge Graph Explorer</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Multi-hop relationship discovery across Drugs, Conditions, and Trials</div>', unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Multi-Hop Query", "Graph Entity Overview"])

    with tab1:
        st.markdown("#### Discover Trials by Joint Relationships")
        c_drug, c_cond = st.columns(2)
        with c_drug:
            drug_input = st.text_input("Enter Drug / Intervention:", placeholder="e.g. Omega 3, Metformin, Pembrolizumab")
        with c_cond:
            cond_input = st.text_input("Enter Condition / Disease:", placeholder="e.g. Diabetes, Cancer, Periodontal")

        if st.button("Search Connected Trials (Multi-Hop)", type="primary"):
            if drug_input and cond_input:
                results = graph_builder.find_trials_by_drug_and_condition(drug_input, cond_input)
            elif drug_input:
                results = graph_builder.find_trials_by_drug(drug_input)
            elif cond_input:
                results = graph_builder.find_trials_by_condition(cond_input)
            else:
                results = []

            if results:
                st.success(f"Discovered {len(results)} connected trials matching relationship constraints.")
                st.dataframe(pd.DataFrame(results))
            else:
                st.info("No connected trials found matching those exact relationships.")

    with tab2:
        stats = graph_builder.get_statistics()
        st.json(stats)
        st.markdown("#### Sample Known Drugs & Conditions in Graph")
        col_d, col_c = st.columns(2)
        with col_d:
            st.markdown("**Sample Drugs:**")
            drugs = list(graph_builder.nodes.get("Drug", {}).keys())[:20]
            st.write(drugs or "None indexed yet")
        with col_c:
            st.markdown("**Sample Conditions:**")
            conds = list(graph_builder.nodes.get("Condition", {}).keys())[:20]
            st.write(conds or "None indexed yet")

# ================= PAGE 5: DOCUMENT MANAGEMENT =================
elif page == "Document Management":
    st.markdown('<div class="main-header">Document Management</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Upload clinical trial protocols, PDFs, and manage vector indices</div>', unsafe_allow_html=True)

    uploaded_file = st.file_uploader("Upload Clinical Protocol (PDF, TXT, or JSON)", type=["pdf", "txt", "json", "md"])
    doc_nct = st.text_input("Associated NCT ID (optional)", value="GENERAL")

    if uploaded_file and st.button("Parse and Index Document", type="primary"):
        save_path = settings.SAMPLE_DOCS_DIR / uploaded_file.name
        with open(save_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        with st.spinner("Extracting text, chunking, and upserting embeddings..."):
            ingest_res = ingestion_pipeline.ingest_document(str(save_path), nct_id=doc_nct)
            st.success(f"Indexed {ingest_res['chunks_indexed']} chunks from '{uploaded_file.name}'!")

    st.markdown("### Indexed Sample Documents")
    doc_files = list(settings.SAMPLE_DOCS_DIR.glob("*.*"))
    if doc_files:
        for df in doc_files:
            st.markdown(f"- **{df.name}** ({df.stat().st_size} bytes)")
    else:
        st.info("No external documents uploaded yet.")

# ================= PAGE 6: EVALUATION AND MONITORING =================
elif page == "Evaluation & Monitoring":
    st.markdown('<div class="main-header">Evaluation & Monitoring</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">RAG quality benchmarks, safety adherence, and estimated costs</div>', unsafe_allow_html=True)

    tab_eval, tab_cost = st.tabs(["RAG Quality Benchmark", "Cost & Latency Tracking"])

    with tab_eval:
        if st.button("Run Full 15-Question Evaluation Benchmark"):
            with st.spinner("Running evaluation suite..."):
                eval_data = rag_evaluator.run_evaluation()
                st.success("Evaluation benchmark complete!")
        else:
            eval_data = rag_evaluator.get_latest_results()

        metrics = eval_data.get("metrics", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Safety Refusal Accuracy", f"{metrics.get('safety_refusal_accuracy', 100.0)}%")
        m2.metric("Citation Coverage", f"{metrics.get('citation_coverage_rate', 0.0)}%")
        m3.metric("Faithfulness Score", f"{metrics.get('faithfulness_score', 100.0)}%")
        m4.metric("Avg Latency", f"{metrics.get('average_latency_ms', 0.0):.1f} ms")

        st.markdown("#### Test Records Detail")
        records = eval_data.get("test_records", [])
        if records:
            st.dataframe(pd.DataFrame(records))

    with tab_cost:
        summary = cost_tracker.get_summary()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Queries", summary.get("total_queries", 0))
        c2.metric("Cache Hit Rate", f"{summary.get('cache_hit_rate_pct', 0.0)}%")
        c3.metric("Total Prompt Tokens", summary.get("total_prompt_tokens", 0))
        c4.metric("Estimated Cost (USD)", f"${summary.get('total_estimated_cost_usd', 0.0):.6f}")

        st.markdown(f"*{summary.get('disclaimer')}*")
        st.markdown("#### Average Agent Latencies (ms)")
        st.json(summary.get("average_agent_latencies_ms", {}))
