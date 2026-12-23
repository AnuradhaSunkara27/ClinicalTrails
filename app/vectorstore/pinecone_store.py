"""Vector Store integration: Amazon Bedrock embeddings + Pinecone with local fallback."""

import json
import math
import hashlib
from typing import List, Dict, Any, Optional
import numpy as np

from app.config import settings
from app.monitoring.logging_config import logger

EMBEDDING_DIM = 1536


class EmbeddingService:
    """Generates dense vector embeddings using AWS Bedrock or local deterministic fallback."""

    def __init__(self):
        self.bedrock_client = None
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            try:
                import boto3
                self.bedrock_client = boto3.client(
                    service_name="bedrock-runtime",
                    region_name=settings.AWS_REGION,
                    aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                    aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                )
                logger.info(f"Initialized AWS Bedrock runtime client in {settings.AWS_REGION}")
            except Exception as e:
                logger.warning(f"Could not initialize AWS Bedrock client: {e}. Using local embeddings.")

    def get_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for text."""
        if not text:
            return [0.0] * EMBEDDING_DIM

        if self.bedrock_client:
            try:
                import json as json_mod
                body = json_mod.dumps({"inputText": text[:8000]})
                response = self.bedrock_client.invoke_model(
                    body=body,
                    modelId=settings.BEDROCK_EMBEDDING_MODEL_ID,
                    accept="application/json",
                    contentType="application/json",
                )
                response_body = json_mod.loads(response.get("body").read())
                embedding = response_body.get("embedding", [])
                if len(embedding) == EMBEDDING_DIM:
                    return embedding
            except Exception as e:
                logger.warning(f"Bedrock embedding invocation failed: {e}. Falling back to local embeddings.")

        return self._local_semantic_embedding(text)

    def _local_semantic_embedding(self, text: str) -> List[float]:
        """High-entropy deterministic dense semantic embedding generator (1536 dim)."""
        vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        words = text.lower().split()
        if not words:
            return vec.tolist()

        for idx, word in enumerate(words):
            # Generate multiple stable hash seeds for each word
            h1 = int(hashlib.md5(word.encode("utf-8")).hexdigest(), 16)
            h2 = int(hashlib.sha1(word.encode("utf-8")).hexdigest(), 16)
            pos1 = h1 % EMBEDDING_DIM
            pos2 = h2 % EMBEDDING_DIM
            sign1 = 1.0 if (h1 & 1) else -1.0
            sign2 = 1.0 if (h2 & 1) else -1.0
            
            # Position-aware weighting
            pos_weight = 1.0 / math.sqrt(idx + 1)
            vec[pos1] += sign1 * (1.0 + pos_weight)
            vec[pos2] += sign2 * (0.5 + pos_weight)

        # L2 Normalize
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec.tolist()


class VectorStore:
    """Vector database manager supporting Pinecone with local JSON vector store fallback."""

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.pinecone_client = None
        self.pinecone_index = None
        self.local_store_file = settings.LOCAL_VECTOR_STORE_FILE
        self.local_records: List[Dict[str, Any]] = []

        if settings.PINECONE_API_KEY:
            try:
                from pinecone import Pinecone
                self.pinecone_client = Pinecone(api_key=settings.PINECONE_API_KEY)
                # Verify or connect to index
                self.pinecone_index = self.pinecone_client.Index(settings.PINECONE_INDEX_NAME)
                logger.info(f"Connected to Pinecone index: {settings.PINECONE_INDEX_NAME}")
            except Exception as e:
                logger.warning(f"Pinecone connection failed: {e}. Operating in local vector store mode.")
                self.pinecone_index = None

        self._load_local_store()

    def _load_local_store(self):
        if self.local_store_file.exists():
            try:
                with open(self.local_store_file, "r", encoding="utf-8") as f:
                    self.local_records = json.load(f)
                    logger.info(f"Loaded {len(self.local_records)} vectors from local store: {self.local_store_file}")
            except Exception as e:
                logger.warning(f"Error loading local vector store: {e}")
                self.local_records = []
        else:
            self.local_records = []

    def _save_local_store(self):
        try:
            with open(self.local_store_file, "w", encoding="utf-8") as f:
                json.dump(self.local_records, f, indent=2)
        except Exception as e:
            logger.error(f"Error saving local vector store: {e}")

    def upsert_chunks(self, chunks: List[Dict[str, Any]]) -> int:
        """Embed and upsert chunks into Pinecone and local vector store."""
        if not chunks:
            return 0

        vectors_to_upsert = []
        for chunk in chunks:
            text = chunk["content"]
            vector = self.embedding_service.get_embedding(text)
            metadata = {
                "chunk_id": chunk["chunk_id"],
                "nct_id": chunk["nct_id"],
                "document_name": chunk["document_name"],
                "page_number": chunk.get("page_number", 1),
                "chunk_index": chunk.get("chunk_index", 0),
                "content": text[:1500]  # Store excerpt in metadata
            }

            vectors_to_upsert.append({
                "id": chunk["chunk_id"],
                "values": vector,
                "metadata": metadata
            })

            # Update local records
            existing_idx = next(
                (i for i, r in enumerate(self.local_records) if r["id"] == chunk["chunk_id"]),
                None
            )
            if existing_idx is not None:
                self.local_records[existing_idx] = {
                    "id": chunk["chunk_id"],
                    "values": vector,
                    "metadata": metadata
                }
            else:
                self.local_records.append({
                    "id": chunk["chunk_id"],
                    "values": vector,
                    "metadata": metadata
                })

        # Upsert to Pinecone if connected
        if self.pinecone_index:
            try:
                # Batch upsert in sizes of 50
                batch_size = 50
                for i in range(0, len(vectors_to_upsert), batch_size):
                    batch = vectors_to_upsert[i:i + batch_size]
                    self.pinecone_index.upsert(vectors=batch)
                logger.info(f"Upserted {len(vectors_to_upsert)} chunks to Pinecone index.")
            except Exception as e:
                logger.warning(f"Pinecone upsert failed: {e}. Stored locally.")

        self._save_local_store()
        return len(chunks)

    def similarity_search(
        self,
        query: str,
        top_k: int = 5,
        filter_nct_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        """Perform semantic similarity search returning top_k matched chunks with scores and citations."""
        query_vec = self.embedding_service.get_embedding(query)

        # 1. Try Pinecone if available
        if self.pinecone_index:
            try:
                filter_dict = {"nct_id": filter_nct_id} if filter_nct_id else None
                res = self.pinecone_index.query(
                    vector=query_vec,
                    top_k=top_k,
                    include_metadata=True,
                    filter=filter_dict
                )
                results = []
                for match in res.get("matches", []):
                    meta = match.get("metadata", {})
                    results.append({
                        "chunk_id": match.get("id"),
                        "score": round(float(match.get("score", 0.0)), 4),
                        "nct_id": meta.get("nct_id"),
                        "document_name": meta.get("document_name"),
                        "page_number": meta.get("page_number", 1),
                        "content": meta.get("content", ""),
                        "source": f"{meta.get('document_name')} (Page {meta.get('page_number', 1)})",
                        "source_url": f"https://clinicaltrials.gov/study/{meta.get('nct_id')}" if meta.get('nct_id') != 'GENERAL' else None
                    })
                if results:
                    return results
            except Exception as e:
                logger.warning(f"Pinecone query failed: {e}. Falling back to local vector store search.")

        # 2. Local vector cosine similarity search
        return self._local_search(query_vec, top_k=top_k, filter_nct_id=filter_nct_id)

    def _local_search(
        self,
        query_vec: List[float],
        top_k: int = 5,
        filter_nct_id: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        if not self.local_records:
            return []

        q_vec = np.array(query_vec, dtype=np.float32)
        q_norm = np.linalg.norm(q_vec)
        if q_norm == 0:
            return []

        scored_items = []
        for rec in self.local_records:
            meta = rec.get("metadata", {})
            if filter_nct_id and meta.get("nct_id") != filter_nct_id:
                continue

            r_vec = np.array(rec["values"], dtype=np.float32)
            r_norm = np.linalg.norm(r_vec)
            if r_norm > 0:
                score = float(np.dot(q_vec, r_vec) / (q_norm * r_norm))
            else:
                score = 0.0

            scored_items.append((score, rec))

        scored_items.sort(key=lambda x: x[0], reverse=True)
        top_matches = scored_items[:top_k]

        formatted = []
        for score, item in top_matches:
            meta = item.get("metadata", {})
            formatted.append({
                "chunk_id": item.get("id"),
                "score": round(score, 4),
                "nct_id": meta.get("nct_id"),
                "document_name": meta.get("document_name"),
                "page_number": meta.get("page_number", 1),
                "content": meta.get("content", ""),
                "source": f"{meta.get('document_name')} (Page {meta.get('page_number', 1)})",
                "source_url": f"https://clinicaltrials.gov/study/{meta.get('nct_id')}" if meta.get('nct_id') != "GENERAL" else None
            })

        return formatted

    def count(self) -> int:
        """Return total indexed vectors."""
        return len(self.local_records)


vector_store = VectorStore()
