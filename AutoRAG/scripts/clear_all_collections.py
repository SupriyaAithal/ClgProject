#!/usr/bin/env python3
"""
Clear all vector database collections and reset the system.
This script removes all ChromaDB collections and resets the registry.
"""

import sys
import logging
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent))

from vector_db_manager import VectorDatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clear_all_collections():
    """Clear all vector database collections and reset registry."""
    try:
        logger.info("=" * 70)
        logger.info("CLEARING ALL VECTOR DATABASE COLLECTIONS")
        logger.info("=" * 70)

        # Initialize vector database manager
        vdb = VectorDatabaseManager()

        # Get current status
        logger.info("\n📊 Current Status:")
        status = vdb.get_global_collections_status()
        logger.info(f"Total workflows: {status.get('total_workflows', 0)}")
        logger.info(f"Total documents: {status.get('total_documents', 0)}")

        # List all collections
        logger.info("\n📚 Collections to be deleted:")
        for (model_name, chunk_type), collection_name in vdb.GLOBAL_COLLECTIONS.items():
            try:
                collection = vdb.client.get_collection(collection_name)
                count = collection.count()
                logger.info(f"  - {collection_name}: {count} vectors")
            except Exception as e:
                logger.info(f"  - {collection_name}: (does not exist)")

        # Ask for confirmation
        print("\n⚠️  WARNING: This will permanently delete all vector embeddings!")
        response = input("Type 'DELETE ALL' to confirm: ")

        if response != "DELETE ALL":
            logger.info("❌ Operation cancelled")
            return False

        # Delete all global collections
        logger.info("\n🗑️  Deleting collections...")
        deleted_count = 0

        for (model_name, chunk_type), collection_name in vdb.GLOBAL_COLLECTIONS.items():
            try:
                vdb.client.delete_collection(collection_name)
                logger.info(f"  ✅ Deleted: {collection_name}")
                deleted_count += 1
            except Exception as e:
                logger.warning(f"  ⚠️  Could not delete {collection_name}: {e}")

        # Delete any other collections that might exist
        logger.info("\n🔍 Checking for additional collections...")
        try:
            all_collections = vdb.client.list_collections()
            for collection in all_collections:
                if collection.name not in vdb.GLOBAL_COLLECTIONS.values():
                    try:
                        vdb.client.delete_collection(collection.name)
                        logger.info(f"  ✅ Deleted additional collection: {collection.name}")
                        deleted_count += 1
                    except Exception as e:
                        logger.warning(f"  ⚠️  Could not delete {collection.name}: {e}")
        except Exception as e:
            logger.warning(f"Could not list additional collections: {e}")

        # Reset registry
        logger.info("\n🔄 Resetting registry...")
        vdb.registry = {
            "document_hashes": {},
            "document_workflows": {},
            "global_collections": {
                collection_name: {
                    "documents": {},
                    "created_at": None
                }
                for collection_name in vdb.GLOBAL_COLLECTIONS.values()
            }
        }
        vdb._save_registry()
        logger.info("  ✅ Registry reset")

        # Re-initialize global collections
        logger.info("\n🔧 Re-initializing empty global collections...")
        vdb._initialize_global_collections()
        logger.info("  ✅ Global collections re-initialized")

        # Verify cleanup
        logger.info("\n✅ Verification:")
        final_status = vdb.get_global_collections_status()
        logger.info(f"Total workflows: {final_status.get('total_workflows', 0)}")
        logger.info(f"Total documents: {final_status.get('total_documents', 0)}")

        for (model_name, chunk_type), collection_name in vdb.GLOBAL_COLLECTIONS.items():
            try:
                collection = vdb.client.get_collection(collection_name)
                count = collection.count()
                logger.info(f"  - {collection_name}: {count} vectors")
            except Exception as e:
                logger.error(f"  - {collection_name}: Error - {e}")

        logger.info("\n" + "=" * 70)
        logger.info(f"✅ Successfully deleted {deleted_count} collections and reset system")
        logger.info("=" * 70)

        return True

    except Exception as e:
        logger.error(f"❌ Error clearing collections: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = clear_all_collections()
    sys.exit(0 if success else 1)
