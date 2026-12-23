"""LangGraph Multi-Agent Workflow with Stateful Execution and Conditional Routing."""

import time
from typing import Dict, Any, List, Optional, TypedDict
from langgraph.graph import StateGraph, END

from app.agents.guardrails import guardrails
from app.agents.planner import planner_agent
from app.agents.retriever import retriever_agent
from app.agents.validator import validator_agent
from app.agents.answer_generator import answer_generator_agent
from app.retrieval.semantic_cache import semantic_cache
from app.monitoring.cost_tracker import cost_tracker
from app.monitoring.logging_config import logger


class AgentState(TypedDict, total=False):
    query: str
    is_safe: bool
    refusal_message: Optional[str]
    plan: Optional[Dict[str, Any]]
    retrieval: Optional[Dict[str, Any]]
    validation: Optional[Dict[str, Any]]
    generation: Optional[Dict[str, Any]]
    final_answer: str
    citations: List[Dict[str, Any]]
    nct_ids: List[str]
    evidence_coverage: float
    contradictions: List[str]
    execution_latencies: Dict[str, float]
    tokens: Dict[str, int]
    cache_hit: bool


# Node 1: Input Guardrails
def run_input_guardrail(state: AgentState) -> AgentState:
    t0 = time.time()
    query = state["query"]
    guard_res = guardrails.evaluate_input(query)
    lat = round((time.time() - t0) * 1000, 2)

    latencies = state.get("execution_latencies", {})
    latencies["guardrails_input"] = lat

    return {
        **state,
        "is_safe": guard_res["is_safe"],
        "refusal_message": guard_res.get("refusal_message"),
        "execution_latencies": latencies
    }


# Node 2: Safety Refusal (when unsafe query is detected)
def run_safety_refusal(state: AgentState) -> AgentState:
    t0 = time.time()
    refusal = state.get("refusal_message") or "Request could not be processed due to safety policies."
    final_text = guardrails.apply_output_guardrails(refusal, has_evidence=False)
    lat = round((time.time() - t0) * 1000, 2)

    latencies = state.get("execution_latencies", {})
    latencies["safety_refusal"] = lat

    return {
        **state,
        "final_answer": final_text,
        "citations": [],
        "nct_ids": [],
        "evidence_coverage": 0.0,
        "contradictions": [],
        "execution_latencies": latencies,
        "tokens": {"prompt": 20, "completion": 40}
    }


# Node 3: Planner Agent
def run_planner(state: AgentState) -> AgentState:
    t0 = time.time()
    plan = planner_agent.plan(state["query"])
    lat = round((time.time() - t0) * 1000, 2)

    latencies = state.get("execution_latencies", {})
    latencies["planner"] = lat

    return {
        **state,
        "plan": plan,
        "execution_latencies": latencies
    }


# Node 4: Retriever Agent
def run_retriever(state: AgentState) -> AgentState:
    t0 = time.time()
    retrieval_output = retriever_agent.retrieve(state["plan"])
    lat = round((time.time() - t0) * 1000, 2)

    latencies = state.get("execution_latencies", {})
    latencies["retriever"] = lat

    return {
        **state,
        "retrieval": retrieval_output,
        "execution_latencies": latencies
    }


# Node 5: Validator Agent
def run_validator(state: AgentState) -> AgentState:
    t0 = time.time()
    val_output = validator_agent.validate(state["retrieval"])
    lat = round((time.time() - t0) * 1000, 2)

    latencies = state.get("execution_latencies", {})
    latencies["validator"] = lat

    return {
        **state,
        "validation": val_output,
        "execution_latencies": latencies
    }


# Node 6: Answer Generator Agent
def run_answer_generator(state: AgentState) -> AgentState:
    t0 = time.time()
    gen_output = answer_generator_agent.generate_answer(
        query=state["query"],
        retrieval_output=state["retrieval"],
        validation_output=state["validation"]
    )
    lat = round((time.time() - t0) * 1000, 2)

    latencies = state.get("execution_latencies", {})
    latencies["answer_generator"] = lat

    return {
        **state,
        "generation": gen_output,
        "citations": gen_output.get("citations", []),
        "nct_ids": gen_output.get("nct_ids", []),
        "tokens": gen_output.get("tokens", {"prompt": 100, "completion": 150}),
        "execution_latencies": latencies
    }


# Node 7: Output Guardrail Agent
def run_output_guardrail(state: AgentState) -> AgentState:
    t0 = time.time()
    raw_answer = state["generation"]["answer_text"]
    has_evidence = state["validation"]["is_sufficient"]
    contradictions = state["validation"]["contradictions"]

    # Layer 2 check: verify citations grounding
    claims = [raw_answer]
    grounding_check = guardrails.verify_grounding(
        claims=claims,
        retrieved_ncts=state.get("nct_ids", []),
        vector_chunks=state["retrieval"].get("vector_results", []),
        graph_records=state["retrieval"].get("graph_results", [])
    )

    if not grounding_check["grounded"]:
        logger.warning(f"Hallucinated citations detected: {grounding_check['hallucinated_citations']}")
        for h in grounding_check["hallucinated_citations"]:
            raw_answer = raw_answer.replace(h, f"{h} [Unverified]")

    # Layer 3 output guardrail
    safe_final = guardrails.apply_output_guardrails(
        raw_answer=raw_answer,
        has_evidence=has_evidence,
        contradictions=contradictions
    )

    lat = round((time.time() - t0) * 1000, 2)
    latencies = state.get("execution_latencies", {})
    latencies["guardrails_output"] = lat

    return {
        **state,
        "final_answer": safe_final,
        "evidence_coverage": state["validation"]["evidence_coverage"],
        "contradictions": contradictions,
        "execution_latencies": latencies
    }


# Conditional Routing Function
def route_after_input_guardrail(state: AgentState) -> str:
    if state.get("is_safe", True):
        return "planner"
    return "safety_refusal"


# Compile LangGraph Workflow
def build_multi_agent_workflow():
    workflow = StateGraph(AgentState)

    workflow.add_node("input_guardrail", run_input_guardrail)
    workflow.add_node("safety_refusal", run_safety_refusal)
    workflow.add_node("planner", run_planner)
    workflow.add_node("retriever", run_retriever)
    workflow.add_node("validator", run_validator)
    workflow.add_node("answer_generator", run_answer_generator)
    workflow.add_node("output_guardrail", run_output_guardrail)

    workflow.set_entry_point("input_guardrail")

    workflow.add_conditional_edges(
        "input_guardrail",
        route_after_input_guardrail,
        {
            "planner": "planner",
            "safety_refusal": "safety_refusal"
        }
    )

    workflow.add_edge("safety_refusal", END)
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "validator")
    workflow.add_edge("validator", "answer_generator")
    workflow.add_edge("answer_generator", "output_guardrail")
    workflow.add_edge("output_guardrail", END)

    return workflow.compile()


app_workflow = build_multi_agent_workflow()


def execute_query(query: str, bypass_cache: bool = False) -> Dict[str, Any]:
    """Execute query with semantic cache check, LangGraph multi-agent flow, and cost tracking."""
    start_time = time.time()

    # 1. Check Semantic Cache
    if not bypass_cache:
        cached_result = semantic_cache.get(query)
        if cached_result:
            duration_ms = (time.time() - start_time) * 1000
            cost_tracker.record_query(
                query=query,
                is_cache_hit=True,
                prompt_tokens=0,
                completion_tokens=0,
                embedding_tokens=10,
                total_time_ms=duration_ms,
                agent_breakdown={"cache_lookup": duration_ms}
            )
            return cached_result

    # 2. Run LangGraph Workflow
    initial_state: AgentState = {
        "query": query,
        "execution_latencies": {},
        "tokens": {"prompt": 0, "completion": 0},
        "cache_hit": False
    }

    final_state = app_workflow.invoke(initial_state)
    total_latency_ms = (time.time() - start_time) * 1000

    result = {
        "query": query,
        "answer": final_state.get("final_answer", ""),
        "citations": final_state.get("citations", []),
        "nct_ids": final_state.get("nct_ids", []),
        "evidence_coverage": final_state.get("evidence_coverage", 0.0),
        "contradictions": final_state.get("contradictions", []),
        "execution_latencies_ms": final_state.get("execution_latencies", {}),
        "total_latency_ms": round(total_latency_ms, 2),
        "is_safe": final_state.get("is_safe", True),
        "cache_hit": False
    }

    # 3. Record tokens and costs
    tokens = final_state.get("tokens", {"prompt": 80, "completion": 120})
    cost_tracker.record_query(
        query=query,
        is_cache_hit=False,
        prompt_tokens=tokens.get("prompt", 80),
        completion_tokens=tokens.get("completion", 120),
        embedding_tokens=25,
        total_time_ms=total_latency_ms,
        agent_breakdown=final_state.get("execution_latencies", {})
    )

    # 4. Cache safe answers with evidence
    if final_state.get("is_safe") and final_state.get("evidence_coverage", 0) > 0:
        semantic_cache.put(query, result)

    return result
