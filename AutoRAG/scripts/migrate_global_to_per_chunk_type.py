#!/usr/bin/env python3
"""
One-time migration script: split global ChromaDB collections into
per-(model, chunk_type) collections.

Before:  4 collections  — bge_large_global, pubmedbert_global, etc.
After:  12 collections — bge_large_recursive, bge_large_semantic, bge_large_propositional, etc.

Usage:
    python -m AutoRAG.scripts.migrate_global_to_per_chunk_type [--vector-db-path PATH]
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from AutoRAG.vector_db_manager import VectorDatabaseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(
        description="Migrate ChromaDB from global collections to per-(model, chunk_type) collections"
    )
    parser.add_argument(
        "--vector-db-path",
        default="./simple_vector_db",
        help="Path to the ChromaDB vector database directory (default: ./simple_vector_db)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only show what would be migrated without making changes",
    )
    args = parser.parse_args()

    db_path = Path(args.vector_db_path)
    if not db_path.exists():
        logger.error(f"Vector DB path does not exist: {db_path}")
        sys.exit(1)

    logger.info(f"Connecting to ChromaDB at {db_path}")
    manager = VectorDatabaseManager(str(db_path))

    if args.dry_run:
        logger.info("=== DRY RUN — no changes will be made ===")
        client = manager.client
        old_names = ["pubmedbert_global", "bge_large_global", "gte_large_global", "med_gte_hybrid_global"]
        for name in old_names:
            try:
                coll = client.get_collection(name)
                count = coll.count()
                # Sample metadata to show chunk_method distribution
                sample = coll.get(include=['metadatas'], limit=min(count, 10000))
                methods = {}
                for m in sample['metadatas']:
                    cm = m.get('chunk_method', 'unknown') if m else 'unknown'
                    methods[cm] = methods.get(cm, 0) + 1
                logger.info(f"  {name}: {count} vectors, chunk_method distribution: {methods}")
            except Exception:
                logger.info(f"  {name}: does not exist")
        return

    result = manager.migrate_global_to_per_chunk_type()
    logger.info(f"\nMigration result:\n{json.dumps(result, indent=2)}")

    if result["status"] == "success":
        logger.info("Migration completed successfully!")
    else:
        logger.warning(f"Migration completed with status: {result['status']}")
        if result["errors"]:
            for err in result["errors"]:
                logger.error(f"  Error: {err}")


if __name__ == "__main__":
    main()
