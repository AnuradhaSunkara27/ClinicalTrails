"""End-to-end Ingestion Pipeline for ClinicalTrials.gov API and Documents."""

import json
from pathlib import Path
from typing import Dict, Any, List, Optional
from app.config import settings
from app.ingestion.clinical_trials_api import ClinicalTrialsAPIClient
from app.ingestion.document_loader import document_loader
from app.ingestion.chunking import chunker
from app.vectorstore.pinecone_store import vector_store
from app.knowledge_graph.graph_builder import graph_builder
from app.retrieval.semantic_cache import semantic_cache
from app.monitoring.logging_config import logger


class IngestionPipeline:
    """Coordinates fetching, parsing, vector embedding, and graph ingestion."""

    def __init__(self):
        self.api_client = ClinicalTrialsAPIClient()
        self.s3_client = None
        if settings.AWS_ACCESS_KEY_ID and settings.AWS_SECRET_ACCESS_KEY:
            try:
                import boto3
                self.s3_client = boto3.client(
                    "s3",
                    region_name=settings.AWS_REGION,
                    aws_access_key_id=settings.AWS_ACCESS_KEY_ID,
                    aws_secret_access_key=settings.AWS_SECRET_ACCESS_KEY,
                )
            except Exception as e:
                logger.warning(f"Could not connect to AWS S3: {e}")

    def run_trial_ingestion(
        self,
        page_size: int = 50,
        max_records: int = 100,
        query_condition: Optional[str] = None,
        query_term: Optional[str] = None
    ) -> Dict[str, Any]:
        """Fetch real trials from ClinicalTrials.gov, store raw/processed, and populate Vector + Graph stores."""
        logger.info(f"Starting trial ingestion (target: {max_records} records)...")
        
        # 1. Fetch raw studies from official API
        raw_studies = self.api_client.fetch_studies(
            page_size=page_size,
            max_records=max_records,
            query_condition=query_condition,
            query_term=query_term
        )

        if not raw_studies:
            logger.warning("No studies retrieved from ClinicalTrials.gov API.")
            return {"status": "warning", "message": "No studies retrieved", "ingested_count": 0}

        # 2. Save raw batch
        raw_file = self.api_client.save_raw_batch(raw_studies)

        # Upload to S3 if configured
        if self.s3_client:
            try:
                s3_key = f"raw/{Path(raw_file).name}"
                self.s3_client.upload_file(raw_file, settings.S3_BUCKET_NAME, s3_key)
                logger.info(f"Uploaded raw batch to S3: s3://{settings.S3_BUCKET_NAME}/{s3_key}")
            except Exception as e:
                logger.warning(f"S3 upload failed: {e}")

        # 3. Clean and normalize records
        normalized_records = [self.api_client.normalize_study(s) for s in raw_studies]
        processed_file = self.api_client.save_normalized_records(normalized_records)

        # 4. Populate Knowledge Graph
        graph_stats = graph_builder.build_from_records(normalized_records)

        # 5. Index trial descriptions into Vector Store
        chunks_to_index = []
        for rec in normalized_records:
            desc_text = f"Title: {rec['title']}\nStatus: {rec['status']}\nPhase: {rec['phase']}\n"
            desc_text += f"Conditions: {', '.join(rec['conditions'])}\nDrugs: {', '.join(rec['drugs'])}\n"
            desc_text += f"Description: {rec['description']}\nEligibility: {rec['eligibility_criteria'][:400]}"
            
            pages = [{
                "nct_id": rec["nct_id"],
                "document_name": f"ClinicalTrials.gov:{rec['nct_id']}",
                "page_number": 1,
                "content": desc_text
            }]
            trial_chunks = chunker.chunk_pages(pages)
            chunks_to_index.extend(trial_chunks)

        indexed_chunks = vector_store.upsert_chunks(chunks_to_index)

        # 6. Invalidate semantic cache due to new data
        semantic_cache.invalidate()

        logger.info(
            f"Ingestion pipeline complete: {len(normalized_records)} trials normalized, "
            f"{indexed_chunks} chunks indexed, Graph stats: {graph_stats}"
        )

        return {
            "status": "success",
            "ingested_count": len(normalized_records),
            "indexed_chunks": indexed_chunks,
            "raw_file": raw_file,
            "processed_file": processed_file,
            "graph_statistics": graph_stats
        }

    def ingest_document(self, file_path: str, nct_id: str = "GENERAL") -> Dict[str, Any]:
        """Ingest external document (PDF, TXT, JSON) into vector store."""
        pages = document_loader.load_document(file_path, nct_id=nct_id)
        chunks = chunker.chunk_pages(pages)
        count = vector_store.upsert_chunks(chunks)

        # Upload document to S3 if configured
        if self.s3_client:
            try:
                s3_key = f"documents/{Path(file_path).name}"
                self.s3_client.upload_file(file_path, settings.S3_BUCKET_NAME, s3_key)
                logger.info(f"Uploaded document to S3: {s3_key}")
            except Exception as e:
                logger.warning(f"S3 upload failed: {e}")

        # Invalidate semantic cache
        semantic_cache.invalidate()

        return {
            "status": "success",
            "document_name": Path(file_path).name,
            "nct_id": nct_id,
            "pages_parsed": len(pages),
            "chunks_indexed": count
        }


ingestion_pipeline = IngestionPipeline()
