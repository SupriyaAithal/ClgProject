#!/usr/bin/env python3
"""
Utility script to fix orphaned documents by linking them to their workflows in VectorDatabaseManager.

This script:
1. Scans all completed workflows
2. Finds documents that are in ChromaDB but not linked in VectorDatabaseManager
3. Links them to their respective workflows

Usage:
    python fix_orphaned_documents.py
"""

import json
import logging
import sys
from pathlib import Path
from datetime import datetime

# Add parent directory to path for imports
script_dir = Path(__file__).parent
project_root = script_dir.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

# Now import after path is set
try:
    from AutoRAG.vector_db_manager import VectorDatabaseManager
except ImportError:
    # Try direct import if package import fails
    from vector_db_manager import VectorDatabaseManager

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def fix_orphaned_documents(base_output_dir: str = None, chroma_db_path: str = None):
    """
    Fix orphaned documents by linking them to workflows in VectorDatabaseManager.

    Args:
        base_output_dir: Base directory containing workflow results
        chroma_db_path: Path to ChromaDB directory

    Returns:
        Number of documents linked
    """
    if not base_output_dir:
        # workflow_results is directly under AutoRAG, not under backend
        base_output_dir = Path(__file__).parent / "workflow_results"
    else:
        base_output_dir = Path(base_output_dir)

    if not chroma_db_path:
        # chroma is directly under AutoRAG
        chroma_db_path = Path(__file__).parent / "chroma"
    else:
        chroma_db_path = Path(chroma_db_path)

    logger.info(f"Scanning for orphaned documents in: {base_output_dir}")
    logger.info(f"Using ChromaDB at: {chroma_db_path}")

    # Initialize VectorDatabaseManager
    try:
        vector_db = VectorDatabaseManager(str(chroma_db_path))
    except Exception as e:
        logger.error(f"Failed to initialize VectorDatabaseManager: {e}")
        return 0

    linked_count = 0
    workflows_processed = 0

    # Scan all workflow directories
    for workflow_dir in base_output_dir.iterdir():
        if not workflow_dir.is_dir():
            continue

        # Skip special directories
        if workflow_dir.name in ['synthetic_dataset', 'corrupted_workflows']:
            continue

        workflow_result_file = workflow_dir / "workflow_result.json"
        if not workflow_result_file.exists():
            continue

        try:
            with open(workflow_result_file, 'r') as f:
                workflow_data = json.load(f)

            if workflow_data.get("status") != "completed":
                continue

            workflow_id = workflow_data.get("workflow_id")
            if not workflow_id:
                continue

            workflows_processed += 1
            processed_docs = workflow_data.get("processed_documents", [])

            if not processed_docs:
                logger.debug(f"No documents in workflow {workflow_id}")
                continue

            # Get current linked documents for this workflow
            current_links = vector_db.registry.get("workflow_documents", {}).get(workflow_id, [])

            # Link each document
            for doc in processed_docs:
                doc_id = doc.get("id")
                if not doc_id:
                    logger.warning(f"Document without ID in workflow {workflow_id}")
                    continue

                # Check if already linked
                if doc_id in current_links:
                    logger.debug(f"Document {doc_id} already linked to workflow {workflow_id}")
                    continue

                # Link the document
                try:
                    result = vector_db.link_document_to_workflow(
                        doc_id=doc_id,
                        workflow_id=workflow_id
                    )

                    if result.get("success"):
                        linked_count += 1
                        doc_name = doc.get('filename', 'unknown')
                        logger.info(f"✅ Linked document '{doc_name}' (ID: {doc_id}) to workflow {workflow_id[:8]}")
                    else:
                        logger.warning(f"Failed to link document {doc_id}: {result.get('error', 'unknown error')}")

                except Exception as link_error:
                    logger.error(f"Exception linking document {doc_id} to workflow {workflow_id}: {link_error}")

        except Exception as e:
            logger.error(f"Error processing workflow {workflow_dir.name}: {e}")
            continue

    logger.info(f"\n{'='*60}")
    logger.info(f"Fix complete:")
    logger.info(f"  Workflows processed: {workflows_processed}")
    logger.info(f"  Documents linked: {linked_count}")
    logger.info(f"{'='*60}\n")

    return linked_count


if __name__ == "__main__":
    import sys

    # Allow custom paths from command line
    base_dir = sys.argv[1] if len(sys.argv) > 1 else None
    chroma_path = sys.argv[2] if len(sys.argv) > 2 else None

    print("\n" + "="*60)
    print("Orphaned Document Fixer")
    print("="*60 + "\n")

    linked = fix_orphaned_documents(base_dir, chroma_path)

    if linked > 0:
        print(f"\n✅ Successfully linked {linked} orphaned documents to their workflows!")
    else:
        print("\n✅ No orphaned documents found. All documents are properly linked.")

    print("\nDone!\n")
