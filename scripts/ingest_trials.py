"""CLI Script to trigger ClinicalTrials.gov real data ingestion."""

import argparse
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.ingestion.pipeline import ingestion_pipeline
from app.monitoring.logging_config import logger


def main():
    parser = argparse.ArgumentParser(description="Ingest real clinical trials from ClinicalTrials.gov")
    parser.add_argument("--count", type=int, default=60, help="Number of records to fetch (50-100 recommended)")
    parser.add_argument("--page-size", type=int, default=30, help="Page size per API request")
    parser.add_argument("--condition", type=str, default=None, help="Filter condition (e.g. 'Diabetes' or 'Cancer')")
    parser.add_argument("--term", type=str, default=None, help="Search term (e.g. 'Immunotherapy')")

    args = parser.parse_args()
    logger.info(f"Starting CLI ingestion of real clinical trials from ClinicalTrials.gov API...")

    result = ingestion_pipeline.run_trial_ingestion(
        page_size=args.page_size,
        max_records=args.count,
        query_condition=args.condition,
        query_term=args.term
    )

    print("\n" + "=" * 50)
    print("INGESTION COMPLETED SUCCESSFULLY")
    print("=" * 50)
    print(f"Status:             {result.get('status')}")
    print(f"Trials Ingested:    {result.get('ingested_count')}")
    print(f"Chunks Indexed:     {result.get('indexed_chunks')}")
    print(f"Raw Output:         {result.get('raw_file')}")
    print(f"Processed Output:   {result.get('processed_file')}")
    stats = result.get('graph_statistics', {})
    print(f"Knowledge Graph:    {stats.get('total_trials')} trials, {stats.get('total_drugs')} drugs, "
          f"{stats.get('total_conditions')} conditions, {stats.get('total_relationships')} relationships")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
