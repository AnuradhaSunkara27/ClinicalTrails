"""CLI Script to initialize and populate Neo4j and Knowledge Graph from processed trials."""

import json
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import settings
from app.knowledge_graph.graph_builder import graph_builder
from app.monitoring.logging_config import logger


def main():
    processed_file = settings.PROCESSED_DATA_DIR / "trials.json"
    if not processed_file.exists():
        logger.error(f"No processed trials found at {processed_file}. Please run scripts/ingest_trials.py first.")
        sys.exit(1)

    with open(processed_file, "r", encoding="utf-8") as f:
        records = json.load(f)

    logger.info(f"Loaded {len(records)} records from {processed_file}. Building Knowledge Graph...")
    stats = graph_builder.build_from_records(records)

    print("\n" + "=" * 50)
    print("KNOWLEDGE GRAPH INITIALIZATION COMPLETE")
    print("=" * 50)
    print(f"Total Trials:       {stats.get('total_trials')}")
    print(f"Total Drugs:        {stats.get('total_drugs')}")
    print(f"Total Conditions:   {stats.get('total_conditions')}")
    print(f"Total Sponsors:     {stats.get('total_sponsors')}")
    print(f"Total Phases:       {stats.get('total_phases')}")
    print(f"Relationships:      {stats.get('total_relationships')}")
    print("=" * 50 + "\n")


if __name__ == "__main__":
    main()
