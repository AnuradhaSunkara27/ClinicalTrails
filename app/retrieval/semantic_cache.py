"""Semantic Cache for conversational QA and retrieval acceleration."""

import json
import time
from typing import Optional, Dict, Any, List
import numpy as np
from app.config import settings
from app.vectorstore.pinecone_store import EmbeddingService
from app.monitoring.logging_config import logger


class SemanticCache:
    """Caches query responses based on embedding semantic similarity."""

    def __init__(self, threshold: float = settings.SEMANTIC_CACHE_THRESHOLD):
        self.threshold = threshold
        self.cache_file = settings.SEMANTIC_CACHE_FILE
        self.embedding_service = EmbeddingService()
        self.entries: List[Dict[str, Any]] = []
        self._load_cache()

    def _load_cache(self):
        if self.cache_file.exists():
            try:
                with open(self.cache_file, "r", encoding="utf-8") as f:
                    self.entries = json.load(f)
                    logger.info(f"Loaded {len(self.entries)} semantic cache entries from {self.cache_file}")
            except Exception as e:
                logger.warning(f"Error loading semantic cache: {e}")
                self.entries = []

    def _save_cache(self):
        try:
            with open(self.cache_file, "w", encoding="utf-8") as f:
                json.dump(self.entries, f, indent=2)
        except Exception as e:
            logger.error(f"Error writing semantic cache: {e}")

    def get(self, query: str) -> Optional[Dict[str, Any]]:
        """Look up semantic cache for a sufficiently similar query."""
        if not self.entries or not query.strip():
            return None

        q_vec = np.array(self.embedding_service.get_embedding(query), dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return None

        best_score = -1.0
        best_entry = None

        for entry in self.entries:
            e_vec = np.array(entry["vector"], dtype=np.float32)
            e_norm = np.linalg.norm(e_vec)
            if e_norm > 0:
                score = float(np.dot(q_vec, e_vec) / (q_norm * e_norm))
                if score > best_score:
                    best_score = score
                    best_entry = entry

        if best_entry and best_score >= self.threshold:
            logger.info(
                f"Semantic cache HIT (score={best_score:.4f} >= {self.threshold}): "
                f"'{query}' ~ '{best_entry['query']}'"
            )
            resp = dict(best_entry["response"])
            resp["cache_hit"] = True
            resp["similarity_score"] = round(best_score, 4)
            return resp

        return None

    def put(self, query: str, response: Dict[str, Any]):
        """Store query and response embedding in cache."""
        try:
            vec = self.embedding_service.get_embedding(query)
            entry = {
                "query": query,
                "timestamp": time.time(),
                "vector": vec,
                "response": response
            }
            # Limit cache size to 500 entries
            self.entries.append(entry)
            if len(self.entries) > 500:
                self.entries.pop(0)
            self._save_cache()
        except Exception as e:
            logger.error(f"Failed to put entry in semantic cache: {e}")

    def invalidate(self):
        """Invalidate the entire cache upon source data updates."""
        self.entries = []
        self._save_cache()
        logger.info("Semantic cache successfully invalidated.")


semantic_cache = SemanticCache()
