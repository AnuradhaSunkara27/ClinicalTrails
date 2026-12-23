"""Cost and Token Usage Tracker.

Tracks prompt tokens, completion tokens, embedding operations, query latency,
and per-agent execution times. Estimates costs using public pricing models.
Note: Reported values are estimates and do not represent direct AWS billing statements.
"""

import json
import time
from typing import Dict, Any, List
from app.config import settings
from app.monitoring.logging_config import logger

# Public reference pricing per 1,000 tokens (USD)
BEDROCK_CLAUDE_INPUT_PER_1K = 0.003
BEDROCK_CLAUDE_OUTPUT_PER_1K = 0.015
BEDROCK_TITAN_EMBED_PER_1K = 0.0001


class CostTracker:
    def __init__(self):
        self.metrics_file = settings.METRICS_FILE
        self._load_metrics()

    def _load_metrics(self):
        if self.metrics_file.exists():
            try:
                with open(self.metrics_file, "r", encoding="utf-8") as f:
                    self.data = json.load(f)
                    return
            except Exception as e:
                logger.warning(f"Could not load metrics file: {e}")
        self.data = {
            "total_queries": 0,
            "cache_hits": 0,
            "total_prompt_tokens": 0,
            "total_completion_tokens": 0,
            "total_embedding_tokens": 0,
            "estimated_llm_cost_usd": 0.0,
            "estimated_embedding_cost_usd": 0.0,
            "total_estimated_cost_usd": 0.0,
            "query_history": [],
            "agent_latencies": {
                "planner": [],
                "retriever": [],
                "validator": [],
                "answer_generator": [],
                "guardrails": []
            }
        }
        self._save_metrics()

    def _save_metrics(self):
        try:
            with open(self.metrics_file, "w", encoding="utf-8") as f:
                json.dump(self.data, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving metrics: {e}")

    def record_query(
        self,
        query: str,
        is_cache_hit: bool,
        prompt_tokens: int,
        completion_tokens: int,
        embedding_tokens: int,
        total_time_ms: float,
        agent_breakdown: Dict[str, float],
    ):
        """Record usage and update estimated costs."""
        self.data["total_queries"] += 1
        if is_cache_hit:
            self.data["cache_hits"] += 1

        self.data["total_prompt_tokens"] += prompt_tokens
        self.data["total_completion_tokens"] += completion_tokens
        self.data["total_embedding_tokens"] += embedding_tokens

        # Calculate estimated cost
        llm_cost = (
            (prompt_tokens / 1000.0) * BEDROCK_CLAUDE_INPUT_PER_1K
            + (completion_tokens / 1000.0) * BEDROCK_CLAUDE_OUTPUT_PER_1K
        )
        embed_cost = (embedding_tokens / 1000.0) * BEDROCK_TITAN_EMBED_PER_1K

        self.data["estimated_llm_cost_usd"] = round(self.data["estimated_llm_cost_usd"] + llm_cost, 6)
        self.data["estimated_embedding_cost_usd"] = round(self.data["estimated_embedding_cost_usd"] + embed_cost, 6)
        self.data["total_estimated_cost_usd"] = round(
            self.data["estimated_llm_cost_usd"] + self.data["estimated_embedding_cost_usd"], 6
        )

        for agent, duration in agent_breakdown.items():
            if agent in self.data["agent_latencies"]:
                self.data["agent_latencies"][agent].append(duration)
                # Keep last 50 entries
                self.data["agent_latencies"][agent] = self.data["agent_latencies"][agent][-50:]

        history_entry = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "query": query,
            "cache_hit": is_cache_hit,
            "tokens": {
                "prompt": prompt_tokens,
                "completion": completion_tokens,
                "embedding": embedding_tokens
            },
            "estimated_cost_usd": round(llm_cost + embed_cost, 6),
            "latency_ms": round(total_time_ms, 2),
            "agent_latencies_ms": agent_breakdown
        }
        self.data["query_history"].append(history_entry)
        self.data["query_history"] = self.data["query_history"][-50:]
        self._save_metrics()

    def get_summary(self) -> Dict[str, Any]:
        """Return high level metrics and cost summary."""
        avg_latencies = {}
        for agent, latencies in self.data["agent_latencies"].items():
            avg_latencies[agent] = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

        cache_hit_rate = (
            round((self.data["cache_hits"] / self.data["total_queries"]) * 100, 2)
            if self.data["total_queries"] > 0
            else 0.0
        )

        return {
            "total_queries": self.data["total_queries"],
            "cache_hits": self.data["cache_hits"],
            "cache_hit_rate_pct": cache_hit_rate,
            "total_prompt_tokens": self.data["total_prompt_tokens"],
            "total_completion_tokens": self.data["total_completion_tokens"],
            "total_embedding_tokens": self.data["total_embedding_tokens"],
            "estimated_llm_cost_usd": self.data["estimated_llm_cost_usd"],
            "estimated_embedding_cost_usd": self.data["estimated_embedding_cost_usd"],
            "total_estimated_cost_usd": self.data["total_estimated_cost_usd"],
            "average_agent_latencies_ms": avg_latencies,
            "disclaimer": "Reported costs are estimations based on public API pricing and not real AWS invoices."
        }


cost_tracker = CostTracker()
